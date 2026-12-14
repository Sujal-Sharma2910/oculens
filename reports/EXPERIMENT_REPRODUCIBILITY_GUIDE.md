# OcuLens AI v3.3 — Experiment Reproducibility Standard

- **Deterministic Seeding:** Every run seeds Python `random`, `numpy`, `torch`, and CUDA (`seed_everything(cfg["seed"])`), plus epoch-indexed augmentation seeds (`seed + epoch * 1_000_003 + idx`).
- **Immutable Partition Separation:** `train` (gradients), `val` (model selection & early stopping), `calibration` (temperature scaling & coverage-risk abstention), and independent `external` cohorts (post-training reporting ONLY).
- **Mandatory Ledger Fields (`reports/experiment_ledger.csv`):** `experiment_id`, `dataset_version`, `split_version`, `architecture`, `seed`, `hardware_profile`, `gpu_model`, `image_size`, `loss`, `optimizer`, `lr`, `train_samples`, `val_samples`, `cal_samples`, `best_epoch`, `val_auroc`, `val_auprc`, `val_sensitivity`, `val_specificity`, `val_balanced_accuracy`, `val_f1`, `cal_temperature`, `cal_ece`, `cal_brier`, `duration_min`, `checkpoint_path`.
- **Pretrained Weight Disclosure:** Only standard `timm`/`torchvision` ImageNet weights are loaded and recorded inside every checkpoint (`weight_source`).
