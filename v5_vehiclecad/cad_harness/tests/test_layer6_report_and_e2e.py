"""Layer 6 tests: 5-probe Security CI, track-separated leaderboard, E2E dry-run & offline rescore."""
from __future__ import annotations

from pathlib import Path
import pytest

from cad_harness.layer1_bundle import Scenario, Track
from cad_harness.layer2_context import PromptContextBuilder
from cad_harness.layer3_runner import ScriptedMockRunner
from cad_harness.layer4_verifier import verify_submission
from cad_harness.layer5a_exporter import export_candidate_stage5a
from cad_harness.layer5b_judge import JudgeScorecard, judge_stage5b_readonly
from cad_harness.layer6_report import (
    aggregate_leaderboard_by_track,
    rescore_vault_directory,
    run_security_ci_probes,
)
from cad_harness.manifest_adapter import EXISTING_GOLDEN_PROTOTYPES, materialize_manifest_part_bundle
from cad_harness.legacy_adapter import EVAL_ADJUSTABLE_PATH, has_build123d

from conftest import CLEAN_BRACKET_SOLUTION

requires_build123d = pytest.mark.skipif(not has_build123d(), reason="Requires build123d 0.13.0 + OCP")


@pytest.mark.skipif(not EVAL_ADJUSTABLE_PATH.exists(), reason="Requires optional upstream adapter")
def test_security_ci_5_of_5_probes_intercepted(synthetic_bracket_bundle) -> None:
    report = run_security_ci_probes(synthetic_bracket_bundle)
    assert report["total_probes"] == 5
    assert report["passed_count"] == 5
    assert report["all_intercepted"] is True


def test_leaderboard_strictly_separates_main_and_advanced_hpdc() -> None:
    def _card(tid: str, scen: str, track: str, sp: int, off: float, cat: str) -> JudgeScorecard:
        return JudgeScorecard(
            schema_version="1.0-stage5b",
            task_id=tid,
            scenario=scen,
            track=track,
            strict_pass=sp,
            continuous_official=off,
            failure_category=cat,
            gates={},
            diagnostic_vector={},
            provenance={},
            failure_reasons=(),
            elapsed_s=1.0,
        )

    cards = [
        _card("S1_A", "S1", Track.MAIN.value, 1, 100.0, "PASS"),
        _card("S3_B", "S3", Track.MAIN.value, 0, 80.0, "ECO_OR_ANTI_CHEAT"),
        _card("S3_G87", "S3", Track.ADVANCED_HPDC.value, 0, 20.0, "STATIC_GEOMETRY"),
        _card("S3_P70", "S3", Track.EXCLUDED_CLASS_A.value, 0, 0.0, "SYNTAX_OR_POLICY"),
    ]
    lbs = aggregate_leaderboard_by_track(cards)
    assert set(lbs.keys()) == {Track.MAIN.value, Track.ADVANCED_HPDC.value}
    assert lbs[Track.MAIN.value].episodes == 2
    assert lbs[Track.MAIN.value].mean_continuous_official == 90.0  # Unpolluted by HPDC or Class-A!
    assert lbs[Track.ADVANCED_HPDC.value].episodes == 1
    assert lbs[Track.ADVANCED_HPDC.value].mean_continuous_official == 20.0


@requires_build123d
def test_e2e_6layer_pipeline_and_offline_rescore(synthetic_bracket_bundle, tmp_path: Path) -> None:
    vault_root = tmp_path / "eval_vault"
    ctx = PromptContextBuilder().build(synthetic_bracket_bundle.public_dir)

    # Round 1 submits bad import (V1 fails); Round 2 fixes to clean bracket (V1+V2+V3 pass!)
    def _supplier(rnd: int, feedback):
        if rnd == 1:
            return "import subprocess\nfrom dataclasses import dataclass\n@dataclass\nclass Params:\n    step_height_delta_mm: float = 0.0\ndef build(p=Params()): return None\n"
        assert feedback is not None and feedback["v1_ok"] is False
        return CLEAN_BRACKET_SOLUTION

    def _verify_cb(sol_py: Path):
        rep = verify_submission(sol_py, synthetic_bracket_bundle.public_dir, run_v2_v3=True, timeout_s=60)
        return {"v1_ok": rep.v1_ok, "v2_ok": rep.v2_ok, "v3_ok": rep.v3_ok}

    runner = ScriptedMockRunner(_supplier, max_rounds=2)
    vault_rec = runner.run_episode(
        ctx,
        public_dir=synthetic_bracket_bundle.public_dir,
        vault_root=vault_root,
        episode_id="ep_e2e_01",
        seed=0,
        verify_fn=_verify_cb,
    )

    # Stage 5A export inside episode vault
    m5a = export_candidate_stage5a(
        vault_rec.solution_path,
        synthetic_bracket_bundle,
        vault_rec.vault_dir / "stage5a",
        timeout_s=90,
    )
    card1 = judge_stage5b_readonly(m5a, synthetic_bracket_bundle, n_samples=2000)
    assert card1.strict_pass == 1

    # Layer 6 Zero-API Offline Rescore from frozen eval_vault/
    rescored = rescore_vault_directory(
        vault_root,
        {synthetic_bracket_bundle.public_spec.task_id: synthetic_bracket_bundle},
        n_samples=2000,
    )
    assert len(rescored) == 1
    assert rescored[0].strict_pass == 1
    assert rescored[0].continuous_official == 100.0


@requires_build123d
def test_real_c71kb_g5_golden_passes_and_s3_baseline_fails_eco(tmp_path: Path) -> None:
    """Real automotive BIW smoke test: C71KB__G_5 golden prototype vs S3 locked baseline_nominal.py."""
    g5_proto = EXISTING_GOLDEN_PROTOTYPES["C71KB__G_5"]
    if not g5_proto.exists():
        pytest.skip("C71KB__G_5 golden prototype not available locally")

    bundle = materialize_manifest_part_bundle("C71KB__G_5", tmp_path / "S3_C71KB__G_5", scenario=Scenario.S3_PARAMETRIC_ECO)

    # 1. Submitting S3 baseline_nominal.py unchanged MUST FAIL Gate 3 (0/8 ECO variants)!
    baseline_py = bundle.public_dir / "assets" / "baseline_nominal.py"
    m5a_base = export_candidate_stage5a(baseline_py, bundle, tmp_path / "s5a_base", timeout_s=120)
    assert m5a_base.execution_ok is True
    card_base = judge_stage5b_readonly(m5a_base, bundle, n_samples=2000)
    assert card_base.strict_pass == 0
    assert card_base.gates["gate3_eco"]["passed_variants"] == 0

    # 2. Submitting golden C71KB__G_5_adjustable.py MUST PASS all gates (including Y=0 symmetry anchor & 8/8 ECO)!
    m5a_gold = export_candidate_stage5a(g5_proto, bundle, tmp_path / "s5a_gold", timeout_s=120)
    assert m5a_gold.execution_ok is True
    assert m5a_gold.coord_table_breaker["tripped"] is False
    card_gold = judge_stage5b_readonly(m5a_gold, bundle, n_samples=6000)
    assert card_gold.strict_pass == 1, f"Real golden G_5 failed: {card_gold.failure_reasons}"
    assert card_gold.gates["gate3_eco"]["passed_variants"] == 8
    assert card_gold.continuous_official == 100.0
