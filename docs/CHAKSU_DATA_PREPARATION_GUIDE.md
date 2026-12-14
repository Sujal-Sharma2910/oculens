# Chákṣu OD/OC Segmentation — Official Archive Preparation & Streaming Guide (v3.3.8)

> **Research Prototype Notice:** Educational & research screening prototype only — NOT a clinical diagnostic system.

## 1. Official Source, Licensing & Attribution

- **Dataset:** Chákṣu — A glaucoma specific fundus image database (1,345 color fundus images: 1,009 official Train [810 Remidio, 104 Bosch, 95 Forus] and 336 official Test [264 Remidio, 41 Bosch, 31 Forus]; 5 expert ophthalmologists; STAPLE fused ground truth).
- **Official Figshare Record:** [Figshare Record 20123135](https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135)
- **Official Figshare API Metadata:** `https://api.figshare.com/v2/articles/20123135` (verified `2026-12-01`)
- **Published Paper:** [Scientific Data / PMC9898274](https://pmc.ncbi.nlm.nih.gov/articles/PMC9898274/)
- **License:** `CC BY 4.0` — attribution and citation are required; OcuLens AI does **not** claim unrestricted medical-data redistribution (`redistributable: false`).

## 2. Official Figshare Archive Structure & Zero-Extraction Streaming

The official Figshare download provides **`Train.zip`** and **`Test.zip`** (~11.33 GB combined compressed, ~230 GB uncompressed). Kaggle's `/kaggle/working` storage cannot hold a full 230 GB extraction, so OcuLens AI v3.3.8 streams individual image and mask members **directly from `Train.zip` and `Test.zip`** without extracting the archives:

Inside `Train.zip` and `Test.zip`:
- `1.0_Original_Fundus_Images/{Bosch, Forus, Remidio}/` — **USED** (original color fundus images, camera identity preserved)
- `2.0_Doctors_Annotations/` — **IGNORED** (individual expert outlines)
- `3.0_Doctors_Annotations_Binary_OD_OC/` — **IGNORED** (individual expert binary masks)
- `4.0_OD_OC_Fusion_Images/` — **IGNORED** (combined OD/OC fusion images; never guessed as two channels)
- `5.0_OD_OC_Mean_Median_Majority_STAPLE/{Bosch, Forus, Remidio}/.../STAPLE/` — **USED** (STAPLE binary OD and OC ground-truth masks only; `Mean`, `Median`, `Majority`, and `Overlay` are excluded)
- `6.0_Glaucoma_Decision/` — **IGNORED** for segmentation training

Why STAPLE? The published Chákṣu paper ([PMC9898274](https://pmc.ncbi.nlm.nih.gov/articles/PMC9898274/)) demonstrates that STAPLE achieves the highest agreement with the five expert ophthalmologists, ahead of majority, median, and mean fusion.

## 3. Archive-Backed Manifest Columns & Collision Safety

`scripts/prepare_chaksu_manifest.py` inspects `Train.zip` and `Test.zip` in-place (zero extraction) and writes archive-backed CSV manifests containing:
- `sample_id` (`<camera>::<normalized_stem>` — prevents collisions if identical filenames exist across `Bosch/`, `Forus/`, and `Remidio/`)
- `camera`, `official_split`, `split`, `patient_id`
- `image_archive`, `image_member`
- `od_mask_archive`, `od_mask_member`
- `oc_mask_archive`, `oc_mask_member`

If STAPLE files are combined OD/OC images without separate OD and OC directories/tokens, the script refuses to guess channel/pixel encoding and stops with an explicit error.

## 4. Strict Official Train / Test Separation & Patient Grouping

- **`Train.zip`** is used **strictly** to generate internal `train` and `val` partitions (`chaksu_train_val_manifest.csv`).
- **`Test.zip`** is written **separately** to `chaksu_train_val_manifest_official_test.csv` (`split="test"` only). Zero official test samples enter `train` or `val` or influence checkpoint selection, early stopping, or hyperparameters.
- **Patient IDs:** If `--metadata-csv` supplies verified `patient_id` values for all official Train samples, grouping is strictly patient-disjoint (`patient_disjoint_guaranteed: true`). Otherwise, an image-level internal split is performed and `patient_disjoint_guaranteed: false` is explicitly recorded.

## 5. Running on Kaggle (No Full Extraction)

```bash
python3 scripts/prepare_chaksu_manifest.py \
  --dataset-root /kaggle/input/your-chaksu-dataset-slug \
  --out-manifest-csv /kaggle/working/oculens/manifests/chaksu_train_val_manifest.csv \
  --val-fraction 0.2 \
  --seed 42
```

Storage & memory footprint:
- **Disk extracted:** `0 GB` (streams directly from read-only `/kaggle/input/.../Train.zip` and `Test.zip`).
- **RAM:** Decodes only the active batch on demand via process-local `_WorkerSafeZipCache` handles (safe across forked PyTorch `DataLoader` workers; handles closed cleanly).
