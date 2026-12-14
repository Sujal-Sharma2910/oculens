from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.hpc_env import detect_hpc_scheduler


class TestManitHPCRelease(unittest.TestCase):
    def test_scheduler_override_selects_pbs_on_login_node(self):
        got = detect_hpc_scheduler(env={"OCULENS_HPC_SCHEDULER": "pbs"}, which_fn=lambda _name: None)
        self.assertEqual(got["scheduler"], "pbs")
        self.assertEqual(got["mode"], "login_or_submit_node")

    def test_chaksu_downloader_dry_run_is_pinned_and_network_free(self):
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/download_chaksu_archives.py"),
                 "--output-dir", td, "--dry-run"],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            meta = json.loads((Path(td) / "chaksu_download_manifest.json").read_text())
            self.assertEqual(meta["archives"]["Train.zip"]["file_id"], 37875672)
            self.assertEqual(meta["archives"]["Test.zip"]["file_id"], 37875687)
            self.assertEqual(meta["archives"]["Train.zip"]["status"], "WOULD_DOWNLOAD")

    def test_hpc_launcher_rejects_unknown_argument(self):
        env = os.environ.copy()
        env["OCULENS_PROJECT_ROOT"] = str(ROOT)
        proc = subprocess.run(
            ["bash", str(ROOT / "platforms/hpc/run_training.sh"), "--not-a-real-option"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Unknown argument", proc.stderr)

    def test_manit_training_submission_dry_run_needs_no_downloaded_data(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env.update({"OCULENS_PROJECT_ROOT": str(ROOT), "OCULENS_MANIT_DATA_ROOT": td, "DRY_RUN": "1"})
            proc = subprocess.run(
                ["bash", str(ROOT / "platforms/hpc/submit_training.sh")],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("qsub -q dgx", proc.stdout)
            self.assertIn("ngpus=1", proc.stdout)
            self.assertIn("Not submitted", proc.stdout)

    def test_official_test_evaluator_refuses_train_rows(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            manifest = td / "bad_manifest.csv"
            manifest.write_text("split\ntrain\n", encoding="utf-8")
            checkpoint = td / "dummy.pt"
            checkpoint.write_bytes(b"placeholder")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/evaluate_chaksu_official_test.py"),
                 "--test-manifest", str(manifest), "--checkpoint", str(checkpoint),
                 "--output-json", str(td / "out.json")],
                cwd=ROOT, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("must contain only split=test", proc.stderr)


if __name__ == "__main__":
    unittest.main()
