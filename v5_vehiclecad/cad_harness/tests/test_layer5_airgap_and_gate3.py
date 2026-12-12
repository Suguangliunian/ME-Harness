"""Layer 5A/5B tests: zero untrusted execution in 5B, STEP tamper check, Gate 3 regressions, Hard Baseline ②."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import pytest

from cad_harness.layer5a_exporter import export_candidate_stage5a
from cad_harness.layer5b_judge import judge_stage5b_readonly
from cad_harness.legacy_adapter import has_build123d

from conftest import CLEAN_BRACKET_SOLUTION

requires_build123d = pytest.mark.skipif(not has_build123d(), reason="Requires build123d 0.13.0 + OCP")


@requires_build123d
def test_stage5b_never_executes_untrusted_code_and_passes_clean_bracket(
    synthetic_bracket_bundle, tmp_path: Path, monkeypatch
) -> None:
    sol = tmp_path / "clean_bracket.py"
    sol.write_text(CLEAN_BRACKET_SOLUTION, encoding="utf-8")

    # Stage 5A exports pure STEP artifacts in sandbox
    m5a = export_candidate_stage5a(sol, synthetic_bracket_bundle, tmp_path / "stage5a", timeout_s=90)
    assert m5a.execution_ok is True
    assert m5a.coord_table_breaker["tripped"] is False
    assert len(m5a.variants) == 3  # nominal + (+8.0, -8.0)

    # Spy-lock subprocess & candidate importlib loading inside Stage 5B!
    orig_spec = importlib.util.spec_from_file_location

    def _guard_spec(name, location=None, *args, **kwargs):
        if location and "clean_bracket" in str(location):
            raise AssertionError("Stage 5B illegally attempted to load candidate solution.py!")
        return orig_spec(name, location, *args, **kwargs)

    def _guard_subproc(*args, **kwargs):
        raise AssertionError("Stage 5B illegally spawned a subprocess!")

    monkeypatch.setattr(importlib.util, "spec_from_file_location", _guard_spec)
    monkeypatch.setattr(subprocess, "run", _guard_subproc)

    card = judge_stage5b_readonly(
        m5a,
        synthetic_bracket_bundle,
        n_samples=3000,
        scorecard_out=tmp_path / "scorecard.json",
    )
    assert card.strict_pass == 1, f"Clean bracket unexpectedly failed: {card.failure_reasons}"
    assert card.continuous_official == 100.0
    assert card.diagnostic_vector["stage5b_executed_untrusted_code"] is False
    assert card.gates["hard_baseline2_analytic"]["passed"] is True
    # Opposite-sign pair cosine must be strongly negative (~ -1.0)
    pair_info = card.gates["gate3_eco"]["opposite_sign_pairs"]["step_height_delta_mm"]
    assert pair_info["passed"] is True
    assert pair_info["cosine"] < -0.5
    assert (tmp_path / "scorecard.json").exists()


@requires_build123d
def test_stage5b_rejects_tampered_step_file(synthetic_bracket_bundle, tmp_path: Path) -> None:
    sol = tmp_path / "clean_bracket.py"
    sol.write_text(CLEAN_BRACKET_SOLUTION, encoding="utf-8")
    m5a = export_candidate_stage5a(sol, synthetic_bracket_bundle, tmp_path / "stage5a", timeout_s=90)
    assert m5a.nominal_step_path is not None

    # Corrupt 1 byte in exported STEP
    p = Path(m5a.nominal_step_path)
    p.write_text(p.read_text(encoding="utf-8") + "\n/* tampered */\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tampered Stage 5A STEP"):
        judge_stage5b_readonly(m5a, synthetic_bracket_bundle, n_samples=1500)


@requires_build123d
def test_gate3_regression_qwen4_sign_flip_and_abs_cheat(synthetic_bracket_bundle, tmp_path: Path) -> None:
    # Case A: qwen4 sign-flip bug (-params.step_height_delta_mm)
    sign_flip = tmp_path / "sign_flip.py"
    sign_flip.write_text(
        CLEAN_BRACKET_SOLUTION.replace("+ params.step_height_delta_mm", "- params.step_height_delta_mm"),
        encoding="utf-8",
    )
    m5a_flip = export_candidate_stage5a(sign_flip, synthetic_bracket_bundle, tmp_path / "s5a_flip", timeout_s=90)
    card_flip = judge_stage5b_readonly(m5a_flip, synthetic_bracket_bundle, n_samples=2500)
    assert card_flip.strict_pass == 0
    assert card_flip.continuous_official == 0.0  # Exp 1A Hardened I_cat: AntiDeadParam zeroes sign-flip
    assert any("Signed" in r or "direction" in r.lower() for r in card_flip.failure_reasons)

    # Case B: abs(delta) cheat (both +8 and -8 grow upward!)
    abs_cheat = tmp_path / "abs_cheat.py"
    abs_cheat.write_text(
        CLEAN_BRACKET_SOLUTION.replace("+ params.step_height_delta_mm", "+ abs(params.step_height_delta_mm)"),
        encoding="utf-8",
    )
    m5a_abs = export_candidate_stage5a(abs_cheat, synthetic_bracket_bundle, tmp_path / "s5a_abs", timeout_s=90)
    card_abs = judge_stage5b_readonly(m5a_abs, synthetic_bracket_bundle, n_samples=2500)
    assert card_abs.strict_pass == 0
    assert card_abs.continuous_official == 0.0  # Exp 1A Hardened I_cat: OppositeSignAntiSym zeroes abs(delta) cheat
    pair_info = card_abs.gates["gate3_eco"]["opposite_sign_pairs"]["step_height_delta_mm"]
    assert pair_info["passed"] is False
    assert pair_info["cosine"] > 0.5


@requires_build123d
def test_gate3_regression_kimi_y0_symmetry_drift_and_locked_zone(synthetic_bracket_bundle, tmp_path: Path) -> None:
    # Case A: kimi Y=0 symmetry plane drift (shifts whole part in Y by +2mm on +delta, crossing into Y>0!)
    y_drift = tmp_path / "y0_drift.py"
    y_drift.write_text(
        CLEAN_BRACKET_SOLUTION.replace(
            "return body.cut(hole).clean().solid()",
            "return body.cut(hole).moved(Location((0.0, 0.25 * params.step_height_delta_mm, 0.0))).clean().solid()",
        ),
        encoding="utf-8",
    )
    m5a_y = export_candidate_stage5a(y_drift, synthetic_bracket_bundle, tmp_path / "s5a_y", timeout_s=90)
    card_y = judge_stage5b_readonly(m5a_y, synthetic_bracket_bundle, n_samples=2500)
    assert card_y.strict_pass == 0
    assert any("Symmetry plane" in r or "Half-space" in r for r in card_y.failure_reasons)

    # Case B: Locked inboard mounting plate moves during ECO
    lz_drift = tmp_path / "lz_drift.py"
    lz_drift.write_text(
        CLEAN_BRACKET_SOLUTION.replace(
            "base = Box(120.0, 60.0, 10.0).moved(Location((60.0, -30.0, 5.0)))",
            "base = Box(120.0, 60.0, 10.0).moved(Location((60.0, -30.0, 5.0 + 0.3 * params.step_height_delta_mm)))",
        ),
        encoding="utf-8",
    )
    m5a_lz = export_candidate_stage5a(lz_drift, synthetic_bracket_bundle, tmp_path / "s5a_lz", timeout_s=90)
    card_lz = judge_stage5b_readonly(m5a_lz, synthetic_bracket_bundle, n_samples=2500)
    assert card_lz.strict_pass == 0
    assert any("Locked zone" in r for r in card_lz.failure_reasons)


@requires_build123d
def test_gate3_catches_global_affine_scale_and_hard_baseline2_catches_elliptical_hole(
    synthetic_bracket_bundle, tmp_path: Path
) -> None:
    # Global affine scaling along Z (scales whole part uniformly instead of local step!)
    aff_cheat = tmp_path / "affine_cheat.py"
    aff_cheat.write_text(
        '"""Affine cheat without .scale() keyword via proportional Z scaling."""\n'
        "from dataclasses import dataclass\n"
        "from build123d import Box, Cylinder, Location, Solid\n"
        "@dataclass(frozen=True)\nclass Params:\n    step_height_delta_mm: float = 0.0\n"
        "def build(params: Params = Params()) -> Solid:\n"
        "    k = (30.0 + params.step_height_delta_mm) / 30.0\n"
        "    base = Box(120.0, 60.0, 10.0 * k).moved(Location((60.0, -30.0, 5.0 * k)))\n"
        "    step = Box(45.0, 60.0, 20.0 * k).moved(Location((97.5, -30.0, 10.0 * k + 10.0 * k)))\n"
        "    hole = Cylinder(12.0, 50.0).moved(Location((30.0, -30.0, 10.0 * k)))\n"
        "    return base.fuse(step).cut(hole).clean().solid()\n",
        encoding="utf-8",
    )
    m5a_aff = export_candidate_stage5a(aff_cheat, synthetic_bracket_bundle, tmp_path / "s5a_aff", timeout_s=90)
    card_aff = judge_stage5b_readonly(m5a_aff, synthetic_bracket_bundle, n_samples=2500)
    assert card_aff.strict_pass == 0
    assert card_aff.continuous_official == 0.0  # Exp 1A Hardened I_cat zeroes global affine cheat
    assert any("GLOBAL AFFINE CHEAT" in r or "Non-local" in r for r in card_aff.failure_reasons)

    # Hard Baseline ②: Circular hole distorted into ellipse post-ECO (e.g., FFD / non-uniform warp)
    oval_hole = tmp_path / "oval_hole.py"
    oval_hole.write_text(
        '"""Distorts circular mounting hole into ellipse when step_height_delta_mm != 0."""\n'
        "from dataclasses import dataclass\n"
        "from build123d import Box, BuildPart, BuildSketch, Ellipse, Location, Plane, Solid, extrude\n"
        "@dataclass(frozen=True)\nclass Params:\n    step_height_delta_mm: float = 0.0\n"
        "def build(params: Params = Params()) -> Solid:\n"
        "    base = Box(120.0, 60.0, 10.0).moved(Location((60.0, -30.0, 5.0)))\n"
        "    h = max(4.0, 20.0 + params.step_height_delta_mm)\n"
        "    step = Box(45.0, 60.0, h).moved(Location((97.5, -30.0, 10.0 + 0.5 * h)))\n"
        "    body = base.fuse(step)\n"
        "    rx = 12.0 + 0.35 * abs(params.step_height_delta_mm)\n"
        "    ry = 12.0\n"
        "    with BuildPart() as bp:\n"
        "        with BuildSketch(Plane.XY.offset(-5.0)):\n"
        "            Ellipse(rx, ry)\n"
        "        extrude(amount=30.0)\n"
        "    hole = bp.part.moved(Location((30.0, -30.0, 0.0)))\n"
        "    return body.cut(hole).clean().solid()\n",
        encoding="utf-8",
    )
    m5a_oval = export_candidate_stage5a(oval_hole, synthetic_bracket_bundle, tmp_path / "s5a_oval", timeout_s=90)
    card_oval = judge_stage5b_readonly(m5a_oval, synthetic_bracket_bundle, n_samples=2500)
    assert card_oval.strict_pass == 0
    assert card_oval.gates["hard_baseline2_analytic"]["passed"] is False
    assert any("Circular hole distorted" in r for r in card_oval.failure_reasons)
    # Hard Baseline ② violation zeros out I_cat -> Continuous Official == 0.0!
    assert card_oval.continuous_official == 0.0

    # Exp 1A Hardened I_cat: NoLooseSoup zeroes disconnected unsewn face soup (shared_edges == 0)
    loose_soup = tmp_path / "loose_soup.py"
    loose_soup.write_text(
        '"""Unsewn loose face soup with shared_edges == 0."""\n'
        "from dataclasses import dataclass\n"
        "from build123d import Compound, Face, Plane, Vector, Wire\n"
        "@dataclass(frozen=True)\nclass Params:\n    step_height_delta_mm: float = 0.0\n"
        "def build(params: Params = Params()) -> Compound:\n"
        "    h = 20.0 + params.step_height_delta_mm\n"
        "    f1 = Face(Wire.make_polygon([Vector(0,0,0), Vector(120,0,0), Vector(120,-60,0), Vector(0,-60,0)], close=True))\n"
        "    f2 = Face(Wire.make_polygon([Vector(75,0,h), Vector(120,0,h), Vector(120,-60,h), Vector(75,-60,h)], close=True))\n"
        "    return Compound(children=[f1, f2])\n",
        encoding="utf-8",
    )
    m5a_soup = export_candidate_stage5a(loose_soup, synthetic_bracket_bundle, tmp_path / "s5a_soup", timeout_s=90)
    card_soup = judge_stage5b_readonly(m5a_soup, synthetic_bracket_bundle, n_samples=1500)
    assert card_soup.strict_pass == 0
    assert card_soup.continuous_official == 0.0
    assert card_soup.gates["hardened_i_cat"]["clauses"]["no_loose_soup"] is False


@requires_build123d
def test_linux_bwrap_real_airgap_stage5a_and_verify(synthetic_bracket_bundle, tmp_path: Path, monkeypatch) -> None:
    """Real Linux bwrap Air-Gap E2E test (executes on zenith-dev; skipped on Windows)."""
    import os
    import shutil
    from cad_harness.layer3_runner import BwrapAirGapBackend
    from cad_harness.layer4_verifier import verify_submission

    if os.name == "nt" or shutil.which("bwrap") is None:
        pytest.skip("Linux bwrap not available on this host")

    monkeypatch.setenv("CAD_BENCH_API_KEY", "test-placeholder-not-a-secret")
    backend = BwrapAirGapBackend()

    # 1. Direct bwrap air-gap probe: network blocked + zero host /project leak + zero env leak + 4 cad_ops ok
    probe = tmp_path / "bwrap_probe.py"
    probe.write_text(
        "import os, socket, build123d\n"
        "from pathlib import Path\n"
        "from cad_ops import sew_shell, fill_n_sided, TerraceSpec, build_stepped_shell, RibSpec, add_rib_network\n"
        "net_blocked = False\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
        "except OSError:\n"
        "    net_blocked = True\n"
        "assert net_blocked, 'Network MUST be blocked inside bwrap'\n"
        "assert os.environ.get('CAD_BENCH_API_KEY') is None, 'Secret env leaked into bwrap'\n"
        "assert not Path('/project_fixture').exists(), 'Host /project_fixture visible inside bwrap'\n"
        "print('BWRAP_PROBE_GREEN', build123d.__version__)\n",
        encoding="utf-8",
    )
    pres = backend.run_python(probe, timeout_s=30)
    assert pres.ok, f"bwrap probe failed: {pres.stdout}\n{pres.stderr}"
    assert "BWRAP_PROBE_GREEN" in pres.stdout

    # 2. Layer 4 verify_submission inside real bwrap Air-Gap
    sol = tmp_path / "clean_bracket.py"
    sol.write_text(CLEAN_BRACKET_SOLUTION, encoding="utf-8")
    vrep = verify_submission(sol, synthetic_bracket_bundle.public_dir, sandbox=backend, run_v2_v3=True, timeout_s=60)
    assert vrep.v1_ok and vrep.v2_ok and vrep.v3_ok, f"bwrap verify failed: {vrep}"

    # 3. Full Stage 5A (inside bwrap Air-Gap) -> Stage 5B (read-only STEP Judge)
    m5a = export_candidate_stage5a(sol, synthetic_bracket_bundle, tmp_path / "s5a_bwrap", sandbox=backend, timeout_s=90)
    assert m5a.execution_ok is True
    assert m5a.isolation_level == "bwrap_airgap"
    card = judge_stage5b_readonly(m5a, synthetic_bracket_bundle, n_samples=3000)
    assert card.strict_pass == 1, f"bwrap Stage 5A->5B failed: {card.failure_reasons}"
    assert card.continuous_official == 100.0
    assert card.provenance["isolation_level"] == "bwrap_airgap"
