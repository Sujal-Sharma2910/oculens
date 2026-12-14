#!/usr/bin/env python3
r"""
Uploads your 5 trained OcuLens AI checkpoints to a Hugging Face Model Repo
so Hugging Face Spaces can download them cleanly at startup.

Usage:
  .\.venv\Scripts\python.exe scripts\upload_checkpoints_to_hf.py --repo-id <your-hf-username>/oculens-ai-weights --private
"""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi

LOCAL_CHECKPOINTS = [
    Path("artifacts/checkpoints/exp004_joint_multicenter_dg_convnext_tiny_384_best.pt"),
    Path("experiments/exp005/artifacts/exp005d_convnext_multicenter_smdg_dg/exp005d_convnext_multicenter_smdg_dg_best.pt"),
    Path("experiments/exp005/artifacts/exp005e_dinov2_multicenter_smdg_dg/exp005e_dinov2_multicenter_smdg_dg_best.pt"),
    Path("artifacts/checkpoints/stage0_fundus_gatekeeper_best.pt"),
    Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt"),
    Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload OcuLens AI checkpoints to Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. username/oculens-ai-weights")
    parser.add_argument("--private", action="store_true", help="Create the model repo as private")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    for ckpt in LOCAL_CHECKPOINTS:
        if not ckpt.is_file():
            print(f"[SKIP] Missing local file: {ckpt}")
            continue
        print(f"[UPLOAD] {ckpt.name} ({ckpt.stat().st_size / (1024**2):.1f} MB) -> {args.repo_id} ...")
        api.upload_file(
            path_or_fileobj=str(ckpt),
            path_in_repo=ckpt.name,
            repo_id=args.repo_id,
            repo_type="model",
        )
    print(f"[DONE] All available checkpoints uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
