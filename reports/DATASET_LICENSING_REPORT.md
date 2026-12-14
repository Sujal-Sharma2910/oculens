# OcuLens AI v3.3 — Dataset Licensing Verification & Alternative Readiness Report

## 1. Primary Candidate License Verification Ledger — JustRAIGS
- **Official Source:** https://zenodo.org/records/10035093 (Challenge: https://justraigs.grand-challenge.org/justraigs/)
- **Dataset Version:** Zenodo Record 10035093 (101,442 reported train CFPs, ~54.2 GB)
- **License Displayed by Source Rights Metadata:** `CC BY-NC-ND 4.0`
- **Conflicting License Information:** Challenge paper (PMC12882781) and Zenodo description text cite `CC BY-NC-SA`
- **Required Permissions Pending Clarification:**
  - Machine-learning training permitted: **UNCONFIRMED (`null`)**
  - Fine-tuning permitted: **UNCONFIRMED (`null`)**
  - Derived model weights creation/sharing permitted: **UNCONFIRMED (`null`)**
  - Non-commercial research & academic publication permitted: **UNCONFIRMED (`null`)**
- **Verification Date & Evidence:** `null` (Pending written maintainer email from Rotterdam Ophthalmic Institute)
- **Current Gate Status:** **LOCKED (`enabled_for_training: false`)** — Only an authorized human confirmation updating `configs/datasets.yaml` may unlock acquisition or training.

## 2. Alternative Training Dataset Readiness Assessment (Strict Governance)
External-validation cohorts (`REFUGE`, `RIM-ONE DL`, `G1020`, `PAPILA`, `Chákṣu`) are **NOT** repurposed for glaucoma classification training so external benchmarks stay scientifically valid.

| Dataset | Access & License | Images / Patients | Modality & Labels | Existing Role | Legally Cleared for Training Today? |
|---|---|---|---|---|---|
| **JustRAIGS** | Public Zenodo / License conflict | 101,442 / 55,736 | CFP / RG vs NRG | Primary Train Candidate | **NO — Blocked on license clarification** |
| **BRSET** | PhysioNet Credentialed + DUA | 16,266 / 8,524 | CFP / Multilabel + 4-axis IQA | Secondary Train / LatAm External + IQA | **NO — Blocked until PhysioNet DUA completed** |
| **ODIR-5K** | Registration / Non-commercial | 10,000 / 5,000 | CFP / Patient-level OR labels | Optional Auxiliary | **NO — Requires registration & per-eye keyword audit** |
| **AIROGS** | Restricted Zenodo | 101,442 / 54,274 | CFP / 100% JustRAIGS overlap | Excluded | **NO — Restricted + duplicate** |
| **SMDG-19** | Public Kaggle aggregator | 15 composite sets | CFP / Subsumes external sets | Excluded | **NO — Leaks external test cohorts** |
| **Harvard-FairVLMed** | Registration / CC BY-NC-ND 4.0 | 10,000 / 10,000 | **SLO** (not CFP) | Excluded for CFP | **NO — Wrong modality** |
| **REFUGE, RIM-ONE DL, G1020, PAPILA, Chákṣu** | Varied (CC BY 4.0 to registration) | 485–1,345 each | CFP / Clinical + OD/OC masks | External Test & OD/OC Segmentation | **NO (Classification) — Reserved for external test** (`PAPILA` & `Chákṣu` CC BY 4.0 ARE legally cleared for separate OD/OC segmentation experiments!) |

### Verdict
**Full-scale glaucoma classification training remains legally blocked** until you either (1) record written JustRAIGS maintainer clarification in `configs/datasets.yaml`, or (2) complete PhysioNet credentialing + DUA for BRSET and define a harmonized glaucoma label mapping. Separate **OD/OC anatomical segmentation** experiments can legally begin immediately on **PAPILA** and **Chákṣu** (both CC BY 4.0).

## 3. Third-Party Cloud Storage & Processing Policy (v3.3.4)
- Every dataset entry in `configs/datasets.yaml` now carries `third_party_cloud_processing_permitted` (`true`, `false`, or `null` = unknown).
- **Unknown (`null`) or `false` blocks cloud training** (`cloud_environment: true`) at every training entry point (`src/training/train.py`, `src/segmentation/train_segmentation.py`, `src/training/train_iqa.py`).
- Public download availability does **not** automatically authorize uploading medical images to Kaggle or RunPod.


## v3.3.5 Automatic Cloud Enforcement

- `src/data/registry.py` automatically detects hosted cloud runtimes (Kaggle, Google Colab, RunPod) via `detect_cloud_execution_environment()`.
- Effective cloud mode is `actual_cloud_runtime OR explicit_cloud_environment_setting` — passing `cloud_environment=False` cannot disable cloud enforcement inside Kaggle, Colab, or RunPod.
- `third_party_cloud_processing_permitted: true` is required for **both** `training_datasets` and `external_evaluation_datasets` across `src/training/train.py`, `src/segmentation/train_segmentation.py`, and `src/training/train_iqa.py`.
- JustRAIGS ([Zenodo](https://zenodo.org/records/10035093)), BRSET ([PhysioNet](https://physionet.org/content/brazilian-ophthalmological/)), and EyeQ ([GitHub](https://github.com/hzfu/eyeq)) remain blocked for hosted cloud training while `third_party_cloud_processing_permitted` is `null`.


## v3.3.7 Dataset Licensing Corrections

- **PAPILA** ([Nature](https://www.nature.com/articles/s41597-022-01388-1), [Figshare](https://figshare.com/articles/dataset/PAPILA/14798004/1)): Updated to `license_status: CLARIFICATION_REQUIRED_LICENSE_CONFLICT` with `third_party_cloud_processing_permitted: null` — hosted cloud processing is now blocked until license conflicts are independently verified.
- **Chákṣu** ([Figshare](https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135), API `https://api.figshare.com/v2/articles/20123135`, verified `2026-12-01`, [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9898274/)): Official Figshare `CC BY 4.0` metadata preserved (`enabled_for_segmentation: true`, `third_party_cloud_processing_permitted: true`, `attribution_required: true`, `citation_required: true`, `redistributable: false` — unrestricted medical-data redistribution is not claimed).
- **JustRAIGS** ([Zenodo](https://zenodo.org/records/10035093)) and **BRSET** ([PhysioNet](https://physionet.org/content/brazilian-ophthalmological/)) remain strictly locked.


## v3.3.8 Official Chákṣu Archive Streaming Compliance

- Official Chákṣu `Train.zip` and `Test.zip` ([Figshare 20123135](https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135), API `https://api.figshare.com/v2/articles/20123135`, [PMC9898274](https://pmc.ncbi.nlm.nih.gov/articles/PMC9898274/)) are streamed directly from read-only Kaggle input storage without copying or extracting the ~230 GB uncompressed corpus into `/kaggle/working`.
- All prior locks remain intact: **JustRAIGS**, **BRSET**, **PAPILA** (`CLARIFICATION_REQUIRED_LICENSE_CONFLICT`), and **EyeQ** remain cloud-blocked.
