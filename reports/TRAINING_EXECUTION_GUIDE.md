# OcuLens AI v3.3 — Colab Training Execution Guide

1. **Unzip & Install**: Unzip `OcuLens-AI-v3.3.1.zip` to `/content/OcuLens-AI`, then run `pip install -q -r requirements.txt`.
2. **Hardware & Test Check**: Run `python3 -m src.utils.hardware` and `python3 -m unittest discover -s tests -v` (confirm all 32 tests (31 CPU/integration tests + 1 PyTorch+timm smoke test) including `TestPyTorchColabSmokeTests` pass on your Colab GPU!).
3. **Preflight & License Gate**: Run `python3 scripts/preflight_justraigs.py --config configs/datasets.yaml --output-dir reports`. Do NOT proceed to download until written license confirmation is recorded in `configs/datasets.yaml`.
4. **Acquire & Shard (Local SSD)**: Download sequentially with `scripts/phase1_acquire_and_shard.py`, inspect real CSV headers into `configs/justraigs_schema.yaml`, and run `run_full_corpus_pipeline(...)` to produce TAR shards + streaming JSONL manifest.
5. **Generate Splits**: Run `python3 scripts/build_dataset_splits.py --manifest <jsonl> --out-csv data/splits/justraigs_splits.csv`. Review `data/splits/split_statistics.json` for `patient_disjoint_verified` and `evaluation_limitations`.
6. **Train with Auto-Resume**: Run `python3 src/training/train.py --config configs/train_baseline.yaml --auto-resume`. Persist `artifacts/checkpoints` and `reports/` to Google Drive.
7. **External Validation**: Evaluate frozen checkpoints separately on REFUGE, RIM-ONE DL (hospital split), G1020, PAPILA (Protocol A & B), and Chákṣu — never tune hyperparameters on external test cohorts.
