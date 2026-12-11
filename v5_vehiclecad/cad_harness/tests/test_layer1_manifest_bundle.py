"""Layer 1 tests: manifest_24 mapping, track separation, bundle isolation, S3 nominal stripping."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest

from cad_harness.layer1_bundle import (
    BundleIsolationError,
    Scenario,
    Track,
    load_task_bundle,
    verify_bundle_isolation,
)
from cad_harness.manifest_adapter import (
    DEFAULT_MANIFEST_24,
    EXISTING_GOLDEN_PROTOTYPES,
    build_manifest_24_registry,
    materialize_manifest_part_bundle,
    strip_eco_solution_to_nominal_baseline,
)

requires_registry = pytest.mark.skipif(
    not DEFAULT_MANIFEST_24.exists(),
    reason="Requires optional historical manifest via V5_EXTERNAL_DATA_DIR",
)

@requires_registry
def test_manifest_24_registry_counts_tracks_and_y0_anchors() -> None:
    reg = build_manifest_24_registry()
    summary = reg["summary"]
    assert summary["total"] == 24
    assert summary["excluded_class_a"] == 1
    assert summary["advanced_hpdc_track"] == 2
    assert summary["main_track"] == 21
    # Curated 10-15 golden main-track parts (zero blind bulk cleaning!)
    assert 10 <= summary["selected_golden_main"] <= 15
    assert summary["selected_golden_hpdc"] == 2
    assert summary["ready_golden_prototypes"] == len(EXISTING_GOLDEN_PROTOTYPES)

    by_key = {e["part_key"]: e for e in reg["entries"]}
    # Layer C Class-A exclusion
    assert by_key["B31__Part_070"]["track"] == Track.EXCLUDED_CLASS_A.value
    assert by_key["B31__Part_070"]["layer_tier"] == "Layer_C"

    # HPDC Advanced Track with 4 universal primitives
    for hpdc_key in ("C71KB__G_86", "C71KB__G_87"):
        assert by_key[hpdc_key]["track"] == Track.ADVANCED_HPDC.value
        assert by_key[hpdc_key]["cad_ops_profile"] == "hpdc"
        syms = set(by_key[hpdc_key]["allowed_cad_ops_symbols"])
        assert {"sew_shell", "fill_n_sided", "build_stepped_shell", "add_rib_network"}.issubset(syms)

    # Pure native L1 anchor
    assert by_key["C71KB__G_5"]["track"] == Track.MAIN.value
    assert by_key["C71KB__G_5"]["cad_ops_profile"] == "pure_native"
    assert by_key["C71KB__G_5"]["allowed_cad_ops_symbols"] == []

    # Half-car Y=0 symmetry plane anchors auto-inferred
    for y0_key in ("C71KB__G_5", "B31__Part_004", "B31__Part_009", "B31__Part_028", "B31__Part_045"):
        assert by_key[y0_key]["has_y0_symmetry_anchor"] is True
    assert by_key["B31__Part_051"]["has_y0_symmetry_anchor"] is False


@requires_registry
def test_materialize_golden_bundles_and_reject_class_a(tmp_path: Path) -> None:
    # B31__Part_070 must be rejected from Code-CAD main bundles
    with pytest.raises(ValueError, match="Class-A excluded"):
        materialize_manifest_part_bundle("B31__Part_070", tmp_path / "bad_p70")

    for key, exp_track in (
        ("C71KB__G_5", Track.MAIN.value),
        ("B31__Part_004", Track.MAIN.value),
        ("C71KB__G_87", Track.ADVANCED_HPDC.value),
    ):
        bdir = tmp_path / f"S3_{key}"
        bundle = materialize_manifest_part_bundle(key, bdir, scenario=Scenario.S3_PARAMETRIC_ECO)
        assert verify_bundle_isolation(bdir) == []
        assert bundle.public_spec.track == exp_track
        assert bundle.public_spec.baseline_nominal_relpath == "assets/baseline_nominal.py"
        # Ensure S3 baseline_nominal.py is 100% leak-free Python (ZERO ECO identifiers or solution branches!)
        nom_src = (bdir / "public" / "assets" / "baseline_nominal.py").read_text(encoding="utf-8")
        ast.parse(nom_src)
        assert "ECO_METADATA" not in nom_src
        for ep in bundle.private_contract.eco_params:
            assert ep.name not in nom_src, f"ECO param `{ep.name}` leaked into S3 baseline_nominal.py!"
            for alias in ep.aliases:
                assert alias not in nom_src, f"ECO alias `{alias}` leaked into S3 baseline_nominal.py!"


def test_bundle_isolation_catches_leaks_and_contract_tampering(synthetic_bracket_bundle) -> None:
    root = synthetic_bracket_bundle.root

    # 1. Host absolute path leak in public/task.md
    orig_md = (root / "public" / "task.md").read_text(encoding="utf-8")
    (root / "public" / "task.md").write_text(orig_md + "\nRef: Z:/Users/example/secret.step\n", encoding="utf-8")
    with pytest.raises(BundleIsolationError, match="Host absolute path"):
        verify_bundle_isolation(root)
    (root / "public" / "task.md").write_text(orig_md, encoding="utf-8")

    # 2. Private token leak in public/task.md
    (root / "public" / "task.md").write_text(orig_md + "\nSee private/contract.json\n", encoding="utf-8")
    with pytest.raises(BundleIsolationError, match="Private contract token"):
        verify_bundle_isolation(root)
    (root / "public" / "task.md").write_text(orig_md, encoding="utf-8")

    # 3. Tampered private/contract.json SHA-256 mismatch
    cpath = root / "private" / "contract.json"
    cdict = json.loads(cpath.read_text(encoding="utf-8"))
    cdict["reference_face_count"] = 999999
    cpath.write_text(json.dumps(cdict), encoding="utf-8")
    with pytest.raises(BundleIsolationError, match="sha256 mismatch|Tampered"):
        load_task_bundle(root)
