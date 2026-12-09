"""Unit tests for Handoff Gatekeeper (whitelist, forbidden files, symlinks, STEP/JSON, sealing)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from funcad_sandbox.handoff import (
    FORBIDDEN_FILES,
    HandoffViolation,
    create_handoff_bundle,
    unlock_readonly_tree,
    verify_handoff_bundle,
)

VALID_STEP = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"


def _make_valid_design(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "block.step").write_text(VALID_STEP, encoding="utf-8")
    (d / "scene.json").write_text(
        json.dumps({
            "schema_version": "slim_scene_v1",
            "units": "mm",
            "gravity_m_s2": [0, -9.81, 0],
            "bodies": [{"id": "block", "source": "block.step", "fixed": False}],
            "joints": [],
            "tests": [],
        }),
        encoding="utf-8",
    )
    (d / "parts.json").write_text(json.dumps({"body_sources": {"block": "block.step"}}), encoding="utf-8")
    (d / "task_template.py").write_text("PARAMETERS = ()\ndef build(p):\n    pass\n", encoding="utf-8")


class HandoffGatekeeperTests(unittest.TestCase):
    def test_valid_bundle_atomic_seal_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design = root / "design"
            vaults = root / "vaults"
            _make_valid_design(design)

            bundle = create_handoff_bundle(design, vaults_root=vaults, run_id="run1", revision=1)
            try:
                manifest = verify_handoff_bundle(bundle)
                self.assertEqual(manifest["revision"], 1)
                self.assertIn("scene.json", manifest["files"])
                self.assertIn("block.step", manifest["files"])
                self.assertIn("task_template.py", manifest["files"])

                # Tamper with a sealed file and confirm verify_handoff_bundle catches it
                unlock_readonly_tree(bundle)
                (bundle / "block.step").write_text(VALID_STEP + "\n/* tampered */\n", encoding="utf-8")
                with self.assertRaises(HandoffViolation):
                    verify_handoff_bundle(bundle)
            finally:
                unlock_readonly_tree(bundle)

    def test_rejects_every_forbidden_eval_file(self) -> None:
        for fname in sorted(FORBIDDEN_FILES):
            with self.subTest(forbidden_file=fname):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    design = root / "design"
                    _make_valid_design(design)
                    (design / fname).write_text("{}", encoding="utf-8")
                    with self.assertRaises(HandoffViolation):
                        create_handoff_bundle(design, vaults_root=root / "vaults", run_id="r", revision=1)

    def test_rejects_symlink_and_forbidden_dir_and_bad_step_and_nan_json_and_elf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vaults = root / "vaults"

            # 1. Symlink
            d1 = root / "d_sym"
            _make_valid_design(d1)
            os.symlink(d1 / "block.step", d1 / "alias.step")
            with self.assertRaises(HandoffViolation):
                create_handoff_bundle(d1, vaults_root=vaults, run_id="s1", revision=1)

            # 2. Forbidden directory
            d2 = root / "d_dir"
            _make_valid_design(d2)
            (d2 / "reviewer_binding").mkdir()
            (d2 / "reviewer_binding" / "x.py").write_text("x=1\n", encoding="utf-8")
            with self.assertRaises(HandoffViolation):
                create_handoff_bundle(d2, vaults_root=vaults, run_id="s2", revision=1)

            # 3. Bad STEP header
            d3 = root / "d_step"
            _make_valid_design(d3)
            (d3 / "block.step").write_text("NOT_A_VALID_STEP_FILE", encoding="utf-8")
            with self.assertRaises(HandoffViolation):
                create_handoff_bundle(d3, vaults_root=vaults, run_id="s3", revision=1)

            # 4. NaN JSON
            d4 = root / "d_nan"
            _make_valid_design(d4)
            (d4 / "parts.json").write_text('{"x": NaN}', encoding="utf-8")
            with self.assertRaises(HandoffViolation):
                create_handoff_bundle(d4, vaults_root=vaults, run_id="s4", revision=1)

            # 5. ELF binary masquerading as .py
            d5 = root / "d_elf"
            _make_valid_design(d5)
            (d5 / "evil.py").write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 32)
            with self.assertRaises(HandoffViolation):
                create_handoff_bundle(d5, vaults_root=vaults, run_id="s5", revision=1)

            # 6. Path traversal in scene.json body source
            d6 = root / "d_trav"
            _make_valid_design(d6)
            (d6 / "scene.json").write_text(
                json.dumps({
                    "schema_version": "slim_scene_v1",
                    "bodies": [{"id": "block", "source": "../secret.step", "fixed": False}],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(HandoffViolation):
                create_handoff_bundle(d6, vaults_root=vaults, run_id="s6", revision=1)


if __name__ == "__main__":
    unittest.main()
