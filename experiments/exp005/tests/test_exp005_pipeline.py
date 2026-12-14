#!/usr/bin/env python3
"""
Unit tests for EXP005 safeguards, photometric DG augmentations, lockbox scrubber, and YAML configs.
Runs cleanly without GPU or external datasets.
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from experiments.exp005.data_audit_and_scrubber import scrub_smdg19_metadata
from experiments.exp005.dg_augmentations import PhotometricDGPolicy, apply_photometric_dg_augmentation


EXP005_DIR = Path(__file__).resolve().parents[1]


class TestExp005PhotometricDG(unittest.TestCase):
    def test_vflip_guard_raises(self) -> None:
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        bad_policy = PhotometricDGPolicy(vflip_prob=0.5)
        with self.assertRaises(ValueError):
            apply_photometric_dg_augmentation(img, bad_policy, np.random.default_rng(42))

    def test_fov_border_preserved_and_deterministic(self) -> None:
        # Synthetic fundus disc on dead black FOV background
        yy, xx = np.mgrid[0:128, 0:128]
        mask = ((xx - 64) ** 2 + (yy - 64) ** 2) <= 42 ** 2
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[mask] = [180, 95, 55]

        policy = PhotometricDGPolicy(blur_prob=0.0, jpeg_prob=0.0)
        out1 = apply_photometric_dg_augmentation(img, policy, np.random.default_rng(123))
        out2 = apply_photometric_dg_augmentation(img, policy, np.random.default_rng(123))

        self.assertEqual(out1.shape, img.shape)
        self.assertEqual(out1.dtype, np.uint8)
        np.testing.assert_array_equal(out1, out2)
        # Corners must remain dead black (FOV border preserved)
        self.assertEqual(int(out1[0, 0].sum()), 0)
        self.assertEqual(int(out1[0, 127].sum()), 0)
        self.assertEqual(int(out1[127, 0].sum()), 0)
        self.assertEqual(int(out1[127, 127].sum()), 0)


class TestExp005LockboxScrubber(unittest.TestCase):
    def test_scrubber_rejects_lockbox_and_suspects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create synthetic images
            def _save(name: str, val: int) -> Path:
                p = root / name
                arr = np.full((32, 32, 3), val, dtype=np.uint8)
                Image.fromarray(arr).save(p, format="PNG")
                return p

            p_keep_0 = _save("g1020_001.png", 40)
            p_keep_1 = _save("acrima_002.png", 80)
            p_lockbox = _save("mystery_copy.png", 120)
            p_chaksu = _save("chaksu_003.png", 160)
            p_papila = _save("papila_004.png", 200)
            p_suspect = _save("drishti_005.png", 220)

            lockbox_hash = hashlib.sha256(p_lockbox.read_bytes()).hexdigest()

            meta_df = pd.DataFrame(
                [
                    {"names": p_keep_0.name, "types": 0, "source": "G1020"},
                    {"names": p_keep_1.name, "types": 1, "source": "ACRIMA"},
                    {"names": p_lockbox.name, "types": 1, "source": "RIMONE"},  # exact SHA-256 lockbox hit
                    {"names": p_chaksu.name, "types": 1, "source": "Chaksu"},  # excluded source
                    {"names": p_papila.name, "types": 0, "source": "PAPILA"},  # excluded source
                    {"names": p_suspect.name, "types": -1, "source": "DRISHTI"},  # suspect/non-binary
                ]
            )

            scrubbed_df, audit = scrub_smdg19_metadata(meta_df, root, lockbox_hashes={lockbox_hash}, seed=42)
            self.assertEqual(len(scrubbed_df), 2)
            self.assertEqual(audit["kept_rows"], 2)
            self.assertEqual(audit["dropped_excluded_source_chaksu_papila_airogs"], 2)
            self.assertEqual(audit["dropped_exact_sha256_lockbox_overlap"], 1)
            self.assertEqual(audit["dropped_non_binary_or_suspect"], 1)
            self.assertFalse(audit["patient_disjoint_verified"])


class TestExp005Configs(unittest.TestCase):
    def test_all_yaml_configs_enforce_safeguards(self) -> None:
        cfg_files = sorted((EXP005_DIR / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(cfg_files), 3)
        for p in cfg_files:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            sg = cfg["safeguards"]
            self.assertTrue(sg["official_test_excluded"], f"{p.name} must exclude official test")
            self.assertTrue(sg["papila_untouched"], f"{p.name} must keep PAPILA untouched")
            self.assertTrue(sg["preserve_existing_checkpoints"], f"{p.name} must preserve existing checkpoints")
            self.assertFalse(sg["allow_vertical_flip"], f"{p.name} must disable vertical flips")
            self.assertGreaterEqual(int(cfg["training"]["batch_size"]) * int(cfg["training"]["grad_accum_steps"]), 16)


if __name__ == "__main__":
    unittest.main()
