# OcuLens AI v3.3 — Hardware Compatibility & Colab Storage Report

Run `python3 -m src.utils.hardware` inside your active Colab runtime to detect live hardware and print tailored settings.

| Profile | GPU / VRAM | Safe Image Size | Batch × Accum (Eff.) | Precision | Recommended Models | Role |
|---|---|---:|---:|---|---|---|
| **A. Low-resource GPU** | <12 GB VRAM | 256 px | 16 × 4 (64) | fp16 AMP | ResNet-50, EfficientNet-B3 | Baseline & small ablations |
| **B. T4-class GPU** | 12–20 GB (Colab Free T4) | 384 px | 32 × 2 (64) | fp16 AMP | ResNet-50, EfficientNet-B3, ConvNeXt-Tiny | Full-corpus baseline training |
| **C. L4-class GPU** | 20–32 GB (Colab Pro L4) | 512 px | 32 × 2 (64) | bf16 AMP | ResNet-50, EffNetV2-S, ConvNeXt-Tiny/Small | Resolution & loss ablations |
| **D. A100-class GPU** | >=32 GB (Colab Pro+ A100) | 512 px | 64 × 1 (64) | bf16 AMP | All backbones + deep ensembles | Full-scale flagship runs |
| **E. CPU-only** | No CUDA | 256 px | 8 × 4 (32) | float32 | ResNet-50 | Unit/smoke tests & inference only |

## Storage & I/O Architecture
- **High-I/O Local SSD (`/content/oculens_local`)**: Sequential archive extraction, TAR shards, and temporary scratch space. Never read millions of tiny files across mounted Google Drive.
- **Persistent Drive (`/content/drive/MyDrive/OcuLens_Persistent`)**: Checkpoints (`_latest.pt`, `_best.pt`), manifests, experiment ledger CSV, training curves, and preflight reports.
- **OOM Safeguard**: `train.py` catches CUDA OOM, clears cache, halves `batch_size`, and doubles `grad_accum_steps` to preserve effective batch size automatically.
