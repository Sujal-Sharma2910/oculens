#!/usr/bin/env python3
"""
OcuLens AI — Automated Model Naming & Checkpoint Audit CLI.

Scans all PyTorch `.pt` checkpoints across `artifacts/checkpoints/` and
`experiments/*/artifacts/`, inspects actual `state_dict` parameter keys on CPU,
and verifies strict agreement between:
  - Actual neural architecture family inferred from weights
  - Declared checkpoint metadata (`architecture` / `backbone` / `config.model.architecture`)
  - Experiment identifier & checkpoint filename (catching ResNet50 vs ConvNeXt-Tiny mismatches)

Writes `artifacts/audit/model_audit_report.json` and exits non-zero if any
hard architecture mismatch is found.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.ml.checkpoint_audit import audit_checkpoint_state_dict


def _extract_ckpt_fields(ckpt_path: Path) -> Dict[str, Any]:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return {"declared_architecture": "unknown", "state_dict": {}, "experiment_id": ckpt_path.stem, "image_size": 0}

    cfg = ckpt.get("config", {})
    if isinstance(cfg, dict) and isinstance(cfg.get("model"), dict):
        declared = str(cfg["model"].get("architecture", "unknown"))
        img_size = int(ckpt.get("image_size", cfg["model"].get("image_size", 384)))
    else:
        declared = str(ckpt.get("backbone", ckpt.get("architecture", "unknown")))
        img_size = int(ckpt.get("image_size", ckpt.get("preprocess_cfg", {}).get("image_size", 384)))

    if "od_oc_unet" in ckpt_path.name.lower():
        declared = "od_oc_unet"

    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    if not isinstance(state, dict):
        state = {}

    exp_id = str(ckpt.get("experiment_id", ckpt.get("model_version", ckpt_path.stem)))
    return {
        "declared_architecture": declared,
        "state_dict": state,
        "experiment_id": exp_id,
        "image_size": img_size,
    }


def run_repository_checkpoint_audit(repo_root: Path) -> Dict[str, Any]:
    search_dirs = [
        repo_root / "artifacts/checkpoints",
        repo_root / "experiments",
    ]
    pt_files: List[Path] = []
    for d in search_dirs:
        if d.exists():
            pt_files.extend(sorted(d.rglob("*.pt")))

    records: List[Dict[str, Any]] = []
    mismatches = 0
    warnings_count = 0

    for p in pt_files:
        try:
            fields = _extract_ckpt_fields(p)
            rec = audit_checkpoint_state_dict(
                ckpt_path=p,
                declared_architecture=fields["declared_architecture"],
                state_dict=fields["state_dict"],
                experiment_id=fields["experiment_id"],
                input_resolution=fields["image_size"],
                strict=False,
            )
            d = rec.to_dict()
            d["checkpoint_path"] = str(p.relative_to(repo_root))
            records.append(d)
            if rec.status == "mismatch":
                mismatches += 1
            elif rec.status == "warning":
                warnings_count += 1
        except Exception as exc:
            records.append(
                {
                    "checkpoint_name": p.name,
                    "checkpoint_path": str(p.relative_to(repo_root)),
                    "status": "error",
                    "warnings": [str(exc)],
                }
            )
            mismatches += 1

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_checkpoints_audited": len(records),
        "verified_count": sum(1 for r in records if r.get("status") == "verified"),
        "warning_count": warnings_count,
        "mismatch_count": mismatches,
        "all_verified": bool(records) and mismatches == 0 and warnings_count == 0 and all(r.get("status") == "verified" for r in records),
        "checkpoints": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all OcuLens AI checkpoints for architecture/naming consistency.")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output-json", type=Path, default=ROOT / "artifacts/audit/model_audit_report.json")
    args = parser.parse_args()

    report = run_repository_checkpoint_audit(args.repo_root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[AUDIT] Audited {report['total_checkpoints_audited']} checkpoints: "
        f"verified={report['verified_count']}, warnings={report['warning_count']}, mismatches={report['mismatch_count']}"
    )
    print(f"[AUDIT] Saved report -> {args.output_json}")
    if report["mismatch_count"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
