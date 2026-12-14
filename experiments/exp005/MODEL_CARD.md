# OcuLens AI — EXP005 Model Card (Research Prototype)

## Intended Use & Non-Clinical Disclaimer
OcuLens AI (`exp002`–`exp005`) is an **academic and engineering research prototype** for automated referable glaucoma risk estimation from color fundus photography. It is **not** a cleared or approved medical device (not FDA 510(k)/De Novo, not CE-marked, not CDSCO-approved) and must **not** be used for autonomous diagnosis, clinical triage, or treatment decisions without licensed ophthalmic supervision.

## Verified Baselines (Executed on NVIDIA RTX 4050 6 GB)
All baseline metrics below were measured zero-shot on untouched evaluation cohorts (Chákṣu official `Test.zip`, `n=336`; Spanish PAPILA definite cases, `n=420` across 244 patients, with `68` glaucoma-suspect eyes analyzed strictly separately):

| Model | JustRAIGS Val AUROC | Chákṣu Test AUROC | Chákṣu Test ECE | PAPILA External AUROC (95% Patient CI) | PAPILA External AUPRC | PAPILA ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp002` (JustRAIGS ConvNeXt-Tiny) | 0.98467 | 0.86206 | 0.12208 | 0.86697 (0.809–0.919) | 0.76767 | 0.10650 |
| `exp003` (JustRAIGS → Chákṣu FT) | — | **0.94441** | 0.05644 | 0.84937 (0.785–0.907) | 0.72429 | 0.10131 |
| `exp004` (Joint Multi-Center + DG) | 0.98250 | 0.93065 | **0.04475** | **0.87432** | 0.76764 | 0.09464 |
| `exp002 + exp004` (50/50 Logit Ens.) | — | — | — | 0.87122 | **0.77057** | 0.10389 |

*Note: EXP005 (`exp005a`, `exp005b`, `exp005c`, and Experiment D ensembles) training and evaluation metrics are intentionally left blank until executed on the local RTX 4050 GPU.*

## Known Limitations & Honest Scientific Disclosures
1. **Incomplete Patient-Level Metadata:** JustRAIGS does not release patient IDs (only fellow-eye image pairs, which were grouped strictly into the same split in `splits_v3.4_seed42`). Optional SMDG-19 sub-cohorts likewise lack unified patient IDs and are explicitly marked `patient_disjoint_verified=False`. Only PAPILA evaluation uses verified whole-patient clustered bootstrapping (`B=2000`).
2. **Label Harmonization Shift:** JustRAIGS defines referable glaucoma from standardized fundus grading; Chákṣu combines multi-ophthalmologist majority grading across 3 Indian cameras; PAPILA incorporates clinical records (IOP, visual fields, OCT). Binary labels across centers are not clinically identical.
3. **Glaucoma Suspects (`n=68` in PAPILA):** Suspect eyes represent a genuine clinical gray zone and are excluded from binary AUROC/AUPRC to avoid label corruption; calibrated probability monotonicity (`Healthy < Suspect < Confirmed Glaucoma`) is audited separately.
4. **Calibration Under Domain Shift:** Temperature scaling fitted on internal calibration splits achieves strong calibration on Chákṣu (`ECE = 0.0448` on `exp004`) but exhibits residual probability shift on unseen European Topcon cameras (`PAPILA ECE = 0.0946`), requiring site-specific calibration before any prospective pilot.
5. **Negative Ablations Locked Out of EXP005:** Vertical flip augmentation/TTA, inference-time LAB-CLAHE, and Chákṣu-only `od_oc_unet` vCDR fusion all degraded PAPILA generalization in prior controlled tests and are explicitly disabled in EXP005.
