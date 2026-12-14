"""Tests for OcuLens AI v3.3.11 — VS Code Workspace & RTX 4050 4-Epoch Chunked Training."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestVSCodeRTX4050ChunkedTraining(unittest.TestCase):
    def test_vscode_workspace_files_and_rtx4050_config_valid(self) -> None:
        for rel in (
            ".vscode/settings.json",
            ".vscode/tasks.json",
            ".vscode/launch.json",
            ".vscode/extensions.json",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)

        tasks = json.loads((REPO_ROOT / ".vscode/tasks.json").read_text(encoding="utf-8"))["tasks"]
        self.assertGreaterEqual(len(tasks), 8)
        labels = [t["label"] for t in tasks]
        self.assertTrue(any("4-Epoch Chunk" in l for l in labels))

        cfg = yaml.safe_load((REPO_ROOT / "configs/train_chaksu_rtx4050.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["dataset_id"], "chaksu")
        self.assertEqual(cfg["training"]["batch_size"], 2)
        self.assertEqual(cfg["training"]["grad_accum_steps"], 4)
        self.assertEqual(cfg["training"]["epochs_per_chunk"], 4)
        self.assertEqual(cfg["training"]["checkpoint_every"], 4)
        self.assertTrue(cfg["hardware_target"]["use_amp"])

    def test_rtx4050_chunked_training_saves_checkpoint_every_4_epochs_and_auto_resumes(self) -> None:
        from platforms.local_vscode.run_rtx4050_chunks import run_rtx4050_chunks
        from tests.test_oculens_pipeline import TestOcuLensV337SegmentationReadiness

        helper = TestOcuLensV337SegmentationReadiness()
        fake_mods = helper._build_stateful_fake_torch()
        fake_mods["torch"].cuda.is_available = lambda: False

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            manifest = helper._make_seg_fixture(tp)
            ckpt_dir = tp / "ckpts"
            log_dir = tp / "logs"

            # Chunk 1 (epochs 1..4 of 8) -> CHUNK_COMPLETED + epoch_0004 milestone checkpoint
            with mock.patch.dict("sys.modules", fake_mods):
                out1 = run_rtx4050_chunks(
                    config_path=REPO_ROOT / "configs/train_chaksu_rtx4050.yaml",
                    data_dir=tp,
                    manifest_csv=manifest,
                    checkpoint_dir=ckpt_dir,
                    log_dir=log_dir,
                    mode="single-chunk",
                    epochs_override=8,
                    epochs_per_chunk_override=4,
                    checkpoint_every_override=4,
                    batch_size_override=1,
                    grad_accum_override=2,
                    image_size_override=64,
                    num_workers_override=0,
                    no_amp=True,
                )
            self.assertEqual(out1["final_status"], "CHUNK_COMPLETED")
            self.assertEqual(out1["last_completed_epoch"], 4)
            self.assertTrue((ckpt_dir / "od_oc_unet_chaksu_best_epoch_0004.pt").is_file())
            self.assertTrue((ckpt_dir / "od_oc_unet_chaksu_latest.pt").is_file())

            # Chunk 2 (auto-resumes from latest.pt -> epochs 5..8) -> COMPLETED + epoch_0008 milestone checkpoint
            with mock.patch.dict("sys.modules", fake_mods):
                out2 = run_rtx4050_chunks(
                    config_path=REPO_ROOT / "configs/train_chaksu_rtx4050.yaml",
                    data_dir=tp,
                    manifest_csv=manifest,
                    checkpoint_dir=ckpt_dir,
                    log_dir=log_dir,
                    mode="single-chunk",
                    epochs_override=8,
                    epochs_per_chunk_override=4,
                    checkpoint_every_override=4,
                    batch_size_override=1,
                    grad_accum_override=2,
                    image_size_override=64,
                    num_workers_override=0,
                    no_amp=True,
                )
            self.assertEqual(out2["final_status"], "COMPLETED")
            self.assertEqual(out2["last_completed_epoch"], 8)
            self.assertTrue((ckpt_dir / "od_oc_unet_chaksu_best_epoch_0008.pt").is_file())

    def test_rtx4050_all_chunks_mode_runs_all_chunks_sequentially(self) -> None:
        from platforms.local_vscode.run_rtx4050_chunks import run_rtx4050_chunks
        from tests.test_oculens_pipeline import TestOcuLensV337SegmentationReadiness

        helper = TestOcuLensV337SegmentationReadiness()
        fake_mods = helper._build_stateful_fake_torch()
        fake_mods["torch"].cuda.is_available = lambda: False

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            manifest = helper._make_seg_fixture(tp)
            ckpt_dir = tp / "ckpts"
            log_dir = tp / "logs"

            with mock.patch.dict("sys.modules", fake_mods):
                out = run_rtx4050_chunks(
                    config_path=REPO_ROOT / "configs/train_chaksu_rtx4050.yaml",
                    data_dir=tp,
                    manifest_csv=manifest,
                    checkpoint_dir=ckpt_dir,
                    log_dir=log_dir,
                    mode="all-chunks",
                    cooldown_seconds=0,
                    epochs_override=8,
                    epochs_per_chunk_override=4,
                    checkpoint_every_override=4,
                    batch_size_override=1,
                    grad_accum_override=2,
                    image_size_override=64,
                    num_workers_override=0,
                    no_amp=True,
                )
            self.assertEqual(out["final_status"], "COMPLETED")
            self.assertEqual(out["chunks_executed"], 2)
            self.assertEqual(out["last_completed_epoch"], 8)
            self.assertTrue((ckpt_dir / "od_oc_unet_chaksu_best_epoch_0004.pt").is_file())
            self.assertTrue((ckpt_dir / "od_oc_unet_chaksu_best_epoch_0008.pt").is_file())


if __name__ == "__main__":
    unittest.main()
