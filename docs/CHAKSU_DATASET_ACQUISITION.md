# Chákṣu dataset acquisition and storage

OcuLens uses the official Figshare Chákṣu article (record 20123135, version 2):
https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135

The download utility is `scripts/download_chaksu_archives.py`. It fetches only the two official archives, verifies their pinned byte sizes and MD5 checksums, writes a provenance JSON file, and **does not extract** the data.

| Archive | Figshare file ID | Expected bytes | MD5 |
|---|---:|---:|---|
| Train.zip | 37875672 | 8,629,271,653 | `116970c47a89d435523f5c371b8d74a6` |
| Test.zip | 37875687 | 2,704,908,552 | `9fdac2596e1e884c7a19dabce1ee7339` |

Total compressed size is approximately 10.56 GiB (about 11.33 decimal GB). The dataset documentation estimates roughly 230 GB uncompressed. Keep both ZIP files on persistent storage and stream members directly; do not extract the entire dataset by default.

## Download or verify

```bash
python scripts/download_chaksu_archives.py --output-dir "$HOME/OcuLens-AI-data/chaksu"
python scripts/download_chaksu_archives.py --output-dir "$HOME/OcuLens-AI-data/chaksu" --verify-only
```

Interrupted `.part` downloads can be resumed by rerunning the downloader. The script checks free space before a full acquisition. Use `--dry-run` to inspect what would be downloaded.

## Dataset split safeguards

`scripts/prepare_chaksu_manifest.py` creates:
- `chaksu_train_val.csv`: only official `Train.zip`, internally split into `train` and `val`;
- `chaksu_official_test.csv`: only official `Test.zip`, with `split=test`.

Use the training manifest for model fitting and validation-based checkpoint selection. Use the official test manifest once for independent evaluation after selecting the checkpoint. Never use official Test for early stopping, hyperparameter tuning, or checkpoint selection.

The existing manifest utility targets the documented STAPLE-fused optic-disc/optic-cup annotations. Inspect its output and dataset documentation on the cluster before launching a full run; do not infer mask channel semantics from filenames alone.

## Redistribution and attribution

The official Figshare record displays CC BY 4.0. Comply with the dataset attribution/citation conditions and MANIT data-use/storage policy. The raw dataset is intentionally not embedded in the OcuLens source ZIP: the archives are large, independently versioned data files and should reside in approved persistent HPC data storage. The source ZIP contains only this acquisition utility, checksums, and data-preparation code.

This project is a research prototype, not a clinically validated diagnostic system.
