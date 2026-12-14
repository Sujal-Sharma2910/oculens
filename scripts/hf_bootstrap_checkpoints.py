#!/usr/bin/env python3
"""
Downloads OcuLens AI checkpoints from Hugging Face Hub on container startup
if OCULENS_HF_MODEL_REPO is set and checkpoints are not already present locally.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

CHECKPOINT_MAP = {
    "exp004_joint_multicenter_dg_convnext_tiny_384_best.pt": Path(
        "artifacts/checkpoints/exp004_joint_multicenter_dg_convnext_tiny_384_best.pt"
    ),
    "exp005d_convnext_multicenter_smdg_dg_best.pt": Path(
        "experiments/exp005/artifacts/exp005d_convnext_multicenter_smdg_dg/exp005d_convnext_multicenter_smdg_dg_best.pt"
    ),
    "exp005e_dinov2_multicenter_smdg_dg_best.pt": Path(
        "experiments/exp005/artifacts/exp005e_dinov2_multicenter_smdg_dg/exp005e_dinov2_multicenter_smdg_dg_best.pt"
    ),
    "stage0_fundus_gatekeeper_best.pt": Path(
        "artifacts/checkpoints/stage0_fundus_gatekeeper_best.pt"
    ),
    "od_oc_unet_chaksu_best.pt": Path(
        "artifacts/checkpoints/od_oc_unet_chaksu_best.pt"
    ),
    "exp006b_dr_multicenter_convnext_tiny_512_best.pt": Path(
        "experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt"
    ),
}


def main() -> None:
    repo_id = os.environ.get("OCULENS_HF_MODEL_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip() or None
    if not repo_id:
        print("[Bootstrap] OCULENS_HF_MODEL_REPO not set; using local checkpoints if present.")
        return

    from huggingface_hub import hf_hub_download

    for remote_name, local_path in CHECKPOINT_MAP.items():
        if local_path.is_file():
            continue
        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[Bootstrap] Downloading {remote_name} from {repo_id} ...")
            cached = hf_hub_download(repo_id=repo_id, filename=remote_name, token=token)
            shutil.copy2(cached, local_path)
            print(f"[Bootstrap] Saved -> {local_path}")
        except Exception as exc:
            print(f"[Bootstrap] Skipping optional/missing '{remote_name}': {exc}")


if __name__ == "__main__":
    main()
