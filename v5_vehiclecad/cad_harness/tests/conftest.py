"""Shared fixtures for VehicleCAD-Bench 6-layer CAD-Harness Stage 0 pytest suite."""
from __future__ import annotations

from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad_harness.layer1_bundle import (  # noqa: E402
    EcoParamContract,
    LockedZoneSpec,
    PrivateContract,
    PublicParamRange,
    PublicTaskSpec,
    Scenario,
    SymmetryAnchorSpec,
    TaskBundle,
    Track,
    write_task_bundle,
)
from cad_harness.legacy_adapter import has_build123d  # noqa: E402

requires_build123d = pytest.mark.skipif(
    not has_build123d(),
    reason="Requires build123d 0.13.0 + OCP environment",
)

# Clean half-car parametric bracket (Y <= 0, anchored on Y=0 symmetry plane, circular hole R=12mm,
# stationary mounting base at X in [0, 50], local movable stepped lip at X in [70, 120] along +Z)
CLEAN_BRACKET_SOLUTION = '''"""Clean synthetic half-car parametric bracket with Y=0 anchor & R=12mm hole."""
from __future__ import annotations

from dataclasses import dataclass
from build123d import Box, Cylinder, Location, Plane, Solid

@dataclass(frozen=True)
class Params:
    step_height_delta_mm: float = 0.0

def build(params: Params = Params()) -> Solid:
    # Stationary main base plate: X in [0, 120], Y in [-60, 0] (touches Y=0 symmetry plane!), Z in [0, 10]
    base = Box(120.0, 60.0, 10.0).moved(Location((60.0, -30.0, 5.0)))
    # Local stepped flange on X in [75, 120], Y in [-60, 0], height varies strictly in +Z
    h = max(4.0, 20.0 + params.step_height_delta_mm)
    step = Box(45.0, 60.0, h).moved(Location((97.5, -30.0, 10.0 + 0.5 * h)))
    body = base.fuse(step)
    # True analytic circular mounting hole at (30, -30), R=12mm through Z
    hole = Cylinder(12.0, 40.0).moved(Location((30.0, -30.0, 5.0)))
    return body.cut(hole).clean().solid()
'''


@pytest.fixture()
def synthetic_bracket_bundle(tmp_path: Path) -> TaskBundle:
    """Create a complete synthetic Layer 1 TaskBundle (with optional real GT STEP when build123d available)."""
    bdir = tmp_path / "bundle_S3_SYNTH_BRACKET"
    gt_step_str: str | None = None
    if has_build123d():
        from build123d import Box, Cylinder, Location, export_step

        base = Box(120.0, 60.0, 10.0).moved(Location((60.0, -30.0, 5.0)))
        step = Box(45.0, 60.0, 20.0).moved(Location((97.5, -30.0, 20.0)))
        hole = Cylinder(12.0, 40.0).moved(Location((30.0, -30.0, 5.0)))
        gt = base.fuse(step).cut(hole).clean().solid()
        gt_path = tmp_path / "gt_bracket.step"
        export_step(gt, str(gt_path))
        gt_step_str = str(gt_path)

    pub_spec = PublicTaskSpec(
        schema_version="1.0-stage0",
        task_id="S3_SYNTH_BRACKET",
        title="[S3] Synthetic Half-Car Bracket",
        scenario=Scenario.S3_PARAMETRIC_ECO.value,
        track=Track.MAIN.value,
        layer_tier="Layer_A",
        cad_ops_profile="pure_native",
        allowed_cad_ops_symbols=(),
        part_family="G_mid_beam_anchor",
        target_tier="L1",
        public_params=(
            PublicParamRange(
                name="step_height_delta_mm",
                description="Local stepped flange height change in +Z on X in [75, 120] keeping base & Y=0 anchored.",
                unit="mm",
                public_range=(-10.0, 10.0),
                smoke_delta=2.0,
            ),
        ),
        symmetry_plane_hint="Y=0.0 mm half-car symmetry plane (Y <= 0).",
    )
    priv = PrivateContract(
        schema_version="1.0-stage0",
        task_id="S3_SYNTH_BRACKET",
        part_key="SYNTH__BRACKET",
        scenario=Scenario.S3_PARAMETRIC_ECO.value,
        track=Track.MAIN.value,
        cad_ops_profile="pure_native",
        reference_face_count=10,
        gt_step_path=gt_step_str,
        eco_params=(
            EcoParamContract(
                name="step_height_delta_mm",
                deltas=(8.0, -8.0),
                description="Local Z height change of stepped flange on X in [75, 120].",
                deformation_mode="local_feature",
                expected_active_axis="Z",
                expected_delta_sign=1,
                signed_direction_mode="axis_vector",
                expected_direction_vec=(0.0, 0.0, 1.0),
                min_signed_agreement_frac=0.65,
                min_signed_proj_mm=1.0,
                require_opposite_sign_pairs=True,
                check_bbox_monotonic=True,
                expected_bbox_axis="Z",
                expected_bbox_sign=1,
                min_p90_disp_mm=0.0,
                min_p95_disp_mm=2.5,
                invariant_tol_mm=0.25,
                invariant_fraction_min=0.45,
                active_fraction_min=0.05,
                non_affine_residual_min_mm=1.0,
                non_affine_residual_min_frac=0.08,
                max_global_affine_r2=0.88,
            ),
        ),
        symmetry_anchors=(
            SymmetryAnchorSpec(
                plane_axis="Y",
                plane_coord=0.0,
                band_mm=1.5,
                half_space_side="negative",
                max_drift_mm=0.25,
                p95_drift_mm=0.15,
            ),
        ),
        locked_zones=(
            LockedZoneSpec(
                name="inboard_mounting_plate",
                bbox=(0.0, -60.0, 0.0, 55.0, 0.0, 10.5),
                max_p95_disp_mm=0.25,
                max_disp_mm=0.50,
            ),
        ),
    )
    return write_task_bundle(
        bdir,
        public_spec=pub_spec,
        private_contract=priv,
        task_md="# Synthetic Half-Car Bracket\nImplement `step_height_delta_mm` in pure `build123d`.\n",
    )
