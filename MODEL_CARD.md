# Model Card — OcuLens AI Glaucoma Screening Prototype

- **Intended Use:** Educational and biomedical AI research benchmarking for referable-glaucoma screening from color fundus photographs.
- **Out-of-Scope Use:** Clinical diagnosis, patient triage without clinician oversight, or deployment as a regulated medical device.
- **Primary Training Candidate:** JustRAIGS (101,442 gradable EyePACS CFPs across 55,736 patients and ~500 US centers; gated on CC BY-NC-SA vs CC BY-NC-ND 4.0 license confirmation).
- **Independent External Validation Cohorts (Evaluated Separately):** REFUGE (1,200 CFPs, Zeiss & Canon), RIM-ONE DL (485 disc-cropped CFPs, 3 Spanish hospitals), G1020 (1,020 CFPs, 432 German clinic patients), and PAPILA (488 bilateral CFPs, 244 Spanish patients, dual Protocol A/B suspect handling).
- **Pretrained Weights Disclosure:** Standard ImageNet-1K / ImageNet-21K/22K weights from `timm` / `torchvision`. No unverified ophthalmic weights are loaded.
- **Uncertainty & Abstention:** Validation-fitted temperature scaling + T-pass Monte Carlo Dropout entropy/std + basic sharpness/foreground checks flag uncertain or low-quality inputs for abstention.
- **Explainability Limitations:** Grad-CAM highlights pixels influencing model logits; saliency maps do not prove biological causality or confirm clinical lesions.
- **Metrics Reporting Policy:** No placeholder metrics are reported. Populate actual experiment metrics strictly from `reports/experiment_ledger.csv` after Phase 3–6 runs.
