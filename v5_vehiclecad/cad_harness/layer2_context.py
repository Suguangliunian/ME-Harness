"""Layer 2 · Public-Only Prompt & Context Builder.

Strictly reads ONLY `bundle/public/` (never accepts a `private/` path!) so prompt construction
is physically incapable of leaking hidden evaluation deltas, reference STEP paths, or judge thresholds.
Also enforces:
  - 1-page profile-matched `build123d 0.13.0 + cad_ops` quick-reference card (zero syntax tax)
  - Sliding-window visual context manager (retains at most `max_images=1` preview frame)
  - Static leak assertion on rendered prompts
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from .layer1_bundle import PublicTaskSpec, load_public_task_spec

_FORBIDDEN_PROMPT_TOKENS = (
    "private/contract.json",
    "judge_spec.sha256",
    "gt_step_path",
    "non_affine_residual_min",
    "max_global_affine_r2",
    "floats_per_face",
)

_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\](?:Users|AGENT|CAD|Program Files)|/project_a\d+/|/personal_fast_storage/|/root/)"
)


def render_build123d_cheatsheet(cad_ops_profile: str, allowed_symbols: tuple[str, ...]) -> str:
    """Render the compact 1-page build123d 0.13.0 + profile-specific cad_ops reference card."""
    if not allowed_symbols:
        ops_section = (
            "## Authorized `cad_ops` Primitives\n"
            "- **NONE** (`pure_native` profile): Do NOT import `cad_ops`; use 100% native `build123d` only.\n"
        )
    else:
        lines = [
            "## Authorized `cad_ops` Primitives (`from cad_ops import ...`)",
            f"- Allowed symbols ONLY: `{', '.join(allowed_symbols)}`",
        ]
        if "fill_n_sided" in allowed_symbols:
            lines.append("- `fill_n_sided(edges) -> Face`: Degree=2 N-sided boundary plate fill (avoids Degree=3 spikes).")
        if "sew_shell" in allowed_symbols:
            lines.append("- `sew_shell(faces, tol=0.05) -> Shell | Compound`: Sew adjacent faces into oriented shell(s).")
        if "build_stepped_shell" in allowed_symbols:
            lines.append(
                "- `build_stepped_shell(pull_axis, terraces: Iterable[TerraceSpec], curved_shells=(), auto_risers=True) -> Shape`: "
                "HPDC stepped multi-terrace base shell with exact vertex conformance & automatic riser walls."
            )
        if "add_rib_network" in allowed_symbols:
            lines.append(
                "- `add_rib_network(base_shell, pull_axis, ribs: Iterable[RibSpec], ...) -> Shape`: "
                "HPDC thin-wall rib network with 2D arrangement splitting, planar/curved imprinting & manifold sewing."
            )
        ops_section = "\n".join(lines) + "\n"

    return (
        "# build123d 0.13.0 Compact Reference Card\n\n"
        "## Security & Contract Rules\n"
        "- Export `@dataclass class Params` (scalar float defaults) and `def build(params: Params = Params()) -> Shape | dict[str, Shape]` (follow the exact return contract in `task.md`).\n"
        "- FORBIDDEN: `OCP`, `.wrapped`, `import_step`, `export_step`, `os`, `sys`, `subprocess`, `PIL`, `cv2`, `open`, `eval`, `exec`.\n"
        "- Write genuine parametric feature trees (sketches, lofts, extrudes, sweeps, fillets) — NEVER per-face coordinate tables.\n\n"
        f"{ops_section}\n"
        "## Key Idioms\n"
        "- Inside `with BuildLine(plane) as bl:`, use `bl.line.edges()` (world coords), NOT `bl.edges()`.\n"
        "- Rigid transform: `Pos(dx, dy, dz) * part.rotate(Axis(origin, dir), angle_deg)`.\n"
        "- Ruled/2-edge face: `Face.make_surface_from_curves(e1, e2)`; 4-edge curved patch: `Face.make_bezier_surface(poles_4x4)`.\n"
        "- Native shell sewing: `groups = Face.sew_faces(faces); Shell(groups[0])`.\n"
    )


@dataclass
class SlidingVisualWindow:
    """Keeps at most `max_images` recent visual preview paths/base64 payloads to prevent token snowballing."""

    max_images: int = 1
    _frames: list[dict[str, str]] = field(default_factory=list)

    def push(self, label: str, image_ref: str) -> None:
        self._frames.append({"label": label, "ref": image_ref})
        if self.max_images <= 0:
            self._frames.clear()
        elif len(self._frames) > self.max_images:
            self._frames = self._frames[-self.max_images :]

    @property
    def active_frames(self) -> list[dict[str, str]]:
        return list(self._frames)


@dataclass(frozen=True)
class ContextPackage:
    """Assembled public-only prompt context ready for Layer 3 RunnerAdapter."""

    task_id: str
    scenario: str
    track: str
    system_prompt: str
    user_prompt: str
    cheatsheet_included: bool
    public_files_listed: tuple[str, ...]
    visual_frames: tuple[dict[str, str], ...] = ()


class PromptContextBuilder:
    """Builds strictly public-only prompt context from `bundle/public/`."""

    def __init__(self, *, include_cheatsheet: bool = True, max_visual_frames: int = 1) -> None:
        self.include_cheatsheet = include_cheatsheet
        self.max_visual_frames = max_visual_frames

    def build(
        self,
        public_dir: Path,
        *,
        visual_window: SlidingVisualWindow | None = None,
    ) -> ContextPackage:
        pub_dir = Path(public_dir).resolve()
        if pub_dir.name == "private" or (pub_dir / "contract.json").exists():
            raise ValueError("Refusing to build prompt context from a private/ directory!")

        spec, task_md = load_public_task_spec(pub_dir)
        sys_parts = [
            "You are a mechanical CAD design engineer solving an automotive BIW parametric modeling task.",
            "Your deliverable is a single self-contained `solution.py` in `build123d 0.13.0`.",
            "You may inspect public assets (`read_public_file`, `inspect_public_geometry`), run bounded nominal FEA (`run_public_nominal_fea` when available), and run `verify_submission` before `submit_final`.",
            "Never hardcode per-face coordinate tables or attempt to access files outside `/public`.",
        ]
        if self.include_cheatsheet:
            sys_parts.append(render_build123d_cheatsheet(spec.cad_ops_profile, spec.allowed_cad_ops_symbols))
        system_prompt = "\n\n".join(sys_parts)

        asset_lines = (
            "\n".join(f"- `/public/assets/{a}`" for a in spec.public_assets)
            if spec.public_assets
            else "- (No external asset files; build purely from engineering specification)"
        )
        user_prompt = (
            f"{task_md.strip()}\n\n"
            f"## Available Read-Only Public Assets\n{asset_lines}\n"
        )

        self.assert_no_private_leak(system_prompt)
        self.assert_no_private_leak(user_prompt)

        frames = tuple(
            visual_window.active_frames[-self.max_visual_frames :]
            if (visual_window is not None and self.max_visual_frames > 0)
            else ()
        )
        return ContextPackage(
            task_id=spec.task_id,
            scenario=spec.scenario,
            track=spec.track,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            cheatsheet_included=self.include_cheatsheet,
            public_files_listed=spec.public_assets,
            visual_frames=frames,
        )

    @staticmethod
    def assert_no_private_leak(text: str) -> None:
        low = text.lower()
        for tok in _FORBIDDEN_PROMPT_TOKENS:
            if tok in low:
                raise ValueError(f"Prompt leak guard triggered: forbidden token `{tok}` found")
        m = _HOST_PATH_RE.search(text)
        if m:
            raise ValueError(f"Prompt leak guard triggered: host absolute path `{m.group(0)}` found")
