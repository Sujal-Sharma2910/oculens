#!/usr/bin/env python3
"""Inspect actual Kaggle GPU, VRAM, RAM, storage tiers, packages, and internet availability."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.kaggle_env import detect_kaggle_environment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OcuLens AI — Kaggle Runtime Detector")
    parser.add_argument("--probe-internet", action="store_true")
    args = parser.parse_args()
    print(json.dumps(detect_kaggle_environment(probe_internet=args.probe_internet), indent=2))
