# OcuLens AI v3.3.11 — Ophthalmic AI Research Platform (MANIT HPC + Kaggle + RunPod + Colab)

> **Disclaimer:** OcuLens AI is an educational and research screening prototype. It is **not** a clinical diagnostic system and cannot replace professional ophthalmic assessment.

## Supported Execution Platforms (All Preserved)
1. **MANIT Institutional HPC (Primary Training Environment):** PBS-based acquisition and GPU segmentation workflow; see `platforms/hpc/README.md`.
2. **Kaggle Free GPU (Preserved):** Open `notebooks/OcuLens_AI_Kaggle_Pipeline.ipynb` and read `platforms/kaggle/README.md`. Streams datasets directly from read-only `/kaggle/input` without copying 52 GB to `/kaggle/working`, enforces the ~20 GB output cap, and supports `--max-session-minutes 660` time-aware cross-session resumption.
3. **RunPod GPU Pods (Persistent Network Volume):** See `platforms/runpod/RUNPOD_SETUP_AND_RECOVERY_GUIDE.md`.
4. **Google Colab (Secondary / Debugging):** Open `notebooks/OcuLens_AI_Colab_Pipeline.ipynb`.

## Quick Verification
```bash
python3 -m unittest discover -s tests -v
```


## Institutional HPC Cluster Execution (Primary — MANIT PBS)

See [`platforms/hpc/README.md`](platforms/hpc/README.md) for the MANIT PBS workflow: CPU `long` queue dataset acquisition and manifest preparation, GPU `dgx` / `max_dgx` smoke testing and OD/OC training, persistent checkpoint recovery, and official-test evaluation. Slurm scripts are retained only for other clusters.



## Local VS Code + RTX 4050 (6 GB VRAM) Chunked Training (v3.3.11)

Open `OcuLens-AI` directly in VS Code and see [`platforms/local_vscode/README.md`](platforms/local_vscode/README.md) for `.venv` CUDA setup, zero-extraction Chákṣu ZIP streaming, and 4-epoch chunked training with automatic checkpoint resume.


## Production hardening

Read [`docs/PRODUCTION_HARDENING.md`](docs/PRODUCTION_HARDENING.md) before deploying the API. Production requires a configured API key and durable PostgreSQL; public demo mode must use non-sensitive data only.


## Repository completeness

Before running or deploying the backend, check [`docs/REPOSITORY_COMPLETENESS.md`](docs/REPOSITORY_COMPLETENESS.md). The uploaded source snapshot is missing the first-party `src/data/` package; restore and commit it before inference or tests can run.
