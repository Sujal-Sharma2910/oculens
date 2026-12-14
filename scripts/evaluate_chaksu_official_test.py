#!/usr/bin/env python3
"""Evaluate a selected OD/OC checkpoint once on the untouched official Chákṣu Test split."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation.dataset import ODOCSegmentationDataset, validate_segmentation_manifest
from src.segmentation.train_segmentation import evaluate_segmentation
from src.training.recovery import safe_torch_load


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-manifest', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base-dir', type=Path, default=None)
    p.add_argument('--output-json', type=Path, required=True)
    p.add_argument('--image-size', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--max-visualizations', type=int, default=12)
    p.add_argument('--visualization-dir', type=Path, default=None)
    args = p.parse_args(argv)
    if not args.test_manifest.is_file() or not args.checkpoint.is_file():
        p.error('test manifest and checkpoint must both exist')
    df = pd.read_csv(args.test_manifest)
    if not (df['split'].astype(str).str.strip().str.lower() == 'test').all():
        raise SystemExit('Refusing evaluation: official test manifest must contain only split=test rows.')
    audit = validate_segmentation_manifest(df, base_dir=args.base_dir or args.test_manifest.parent,
                                           verify_sample_decode=True, require_train_val=False)
    import torch
    from torch.utils.data import DataLoader
    from src.segmentation.od_oc_unet import ODOCSegmentationUNet
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ODOCSegmentationUNet().to(device)
    ckpt = safe_torch_load(args.checkpoint, map_location=device)
    if not isinstance(ckpt, dict) or 'state_dict' not in ckpt:
        raise SystemExit('Checkpoint must contain state_dict.')
    model.load_state_dict(ckpt['state_dict'])
    ds = ODOCSegmentationDataset(df, image_size=args.image_size, base_dir=args.base_dir or args.test_manifest.parent)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=max(0, args.num_workers))
    metrics = evaluate_segmentation(model, loader, device)
    result = {
        'evaluation': 'official_chaksu_test', 'split': 'official_test',
        'sample_count': int(len(df)), 'device': device,
        'checkpoint': str(args.checkpoint), 'test_manifest': str(args.test_manifest),
        'manifest_audit': audit, 'metrics': metrics,
        'warning': 'Single-dataset research evaluation; not clinical validation.',
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, default=str), encoding='utf-8')

    # Save a small set of qualitative overlays without changing the evaluation data.
    if args.visualization_dir is not None and args.max_visualizations > 0:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        args.visualization_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        model.eval()
        with torch.no_grad():
            for batch in loader:
                imgs = batch['image'].to(device)
                probs = torch.sigmoid(model(imgs)).cpu().numpy()
                masks = batch['mask'].numpy()
                for i in range(len(probs)):
                    if saved >= args.max_visualizations:
                        break
                    # De-normalize approximately for readable visualization.
                    image = imgs[i].detach().cpu().numpy().transpose(1, 2, 0)
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    image = np.clip(image * std + mean, 0, 1)
                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    axes[0].imshow(image); axes[0].set_title('Fundus')
                    axes[1].imshow(masks[i, 0], cmap='gray'); axes[1].set_title('OD ground truth')
                    axes[1].contour(probs[i, 0] >= 0.5, levels=[0.5], colors='r')
                    axes[2].imshow(masks[i, 1], cmap='gray'); axes[2].set_title('OC ground truth')
                    axes[2].contour(probs[i, 1] >= 0.5, levels=[0.5], colors='r')
                    for ax in axes: ax.axis('off')
                    fig.tight_layout()
                    fig.savefig(args.visualization_dir / f'official_test_{saved:03d}.png', dpi=120)
                    plt.close(fig); saved += 1
                if saved >= args.max_visualizations: break
        result['visualizations_saved'] = saved
        args.output_json.write_text(json.dumps(result, indent=2, default=str), encoding='utf-8')
    ds.close()
    print(json.dumps(result, indent=2, default=str))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
