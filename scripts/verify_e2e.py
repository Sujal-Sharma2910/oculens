#!/usr/bin/env python3
"""
OcuLens AI — Final End-to-End Verification Script.

Runs:
  1. Checkpoint & dataset manifest generation (`scripts/generate_manifests.py`)
  2. Full checkpoint architecture & naming audit (`scripts/audit_models.py`)
  3. Complete backend pytest suite (`tests/test_phase2..6_7`)
  4. Optional live deployment smoke check against Modal/Vercel URL (`--live-url`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_live_url(base_url: str) -> None:
    base = base_url.rstrip("/")
    for path in ["/health", "/api/v1/models", "/api/v1/evaluations", "/api/v1/history"]:
        req = urllib.request.Request(f"{base}{path}", headers={"User-Agent": "OcuLens-Verify/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            assert resp.status == 200, f"Expected 200 on {path}, got {resp.status}"
            data = json.loads(resp.read().decode("utf-8"))
            print(f"[LIVE OK] GET {path} -> 200 (keys={list(data.keys())[:5]})")


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI End-to-End Verification")
    parser.add_argument("--live-url", type=str, default="", help="Optional live FastAPI base URL to smoke-test")
    args = parser.parse_args()

    for cmd in [
        [sys.executable, "scripts/generate_manifests.py"],
        [sys.executable, "scripts/audit_models.py"],
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "tests/test_phase2_ai_pipeline.py",
            "tests/test_phase3_validation_audit.py",
            "tests/test_phase4_backend_cases.py",
            "tests/test_phase6_7_e2e.py",
        ],
    ]:
        print("\n>>> Running:", " ".join(cmd))
        rc = subprocess.run(cmd, cwd=ROOT)
        if rc.returncode != 0:
            sys.exit(rc.returncode)

    if args.live_url:
        print(f"\n>>> Smoke-testing live backend: {args.live_url}")
        check_live_url(args.live_url)

    print("\n[SUCCESS] All Phase 6-7 verification checks passed!")


if __name__ == "__main__":
    main()
