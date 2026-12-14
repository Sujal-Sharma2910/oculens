# OcuLens AI — Direct Repair Patch

**Patch date:** 14 December 2026
**Basis:** The uploaded `OcuLens-AI-main.zip` source archive.
**Scope:** Targeted correctness, security, deployment-configuration, provenance and user-facing wording fixes. This is not a complete production certification or a replacement for the missing source package.

## Changes made

### Backend security and privacy

- Protected case-list, case-detail, inference-history and system-event read endpoints with the same API-key dependency already used for protected write/inference operations.
- Made API-key enforcement fail closed when enabled without a configured key. Production settings now default to enforcement; a non-sensitive public demo must explicitly set `OCULENS_ALLOW_PUBLIC_DEMO=true`.
- Preserved development convenience when the effective environment is development and no key is configured.
- Made the frontend keep the operator-entered API key in `sessionStorage` (existing client behavior) and continue sending it through the shared API client.
- Added expiry cleanup for `screening_cases` as well as inference history. Case-list and case-detail reads also trigger cleanup.
- Changed upload handling to read in bounded chunks and return HTTP 413 once the configured limit is exceeded, before passing the file to image decoding/inference.
- Disabled credentialed CORS when wildcard origins are configured.
- Added a production startup guard requiring PostgreSQL unless an explicitly ephemeral demo database is allowed.

### Case integrity

- Stored OD and OS screening snapshots separately under a single pseudonymous bilateral case, while preserving the latest snapshot at the top level for older clients.
- Aggregated the human-review flag across both stored eye reports.
- Serialized case snapshot read-modify-write updates within an API process and changed the bilateral UI to submit OD and OS analyses sequentially. Multi-worker deployments still need database-level row locking for cross-process concurrency.
- Added regression coverage for preserving both eye reports and case expiration.

### Model audit and research provenance

- Fixed the empty-live-audit false positive: no live checkpoint audits now means `not_audited`, not `verified`.
- Fixed the offline checkpoint audit so an empty checkpoint scan cannot report `all_verified=true`.
- Corrected the saved repository audit summary to show that warnings exist and not all checkpoints are verified.
- Demoted the ensemble and DR model registry entries to `research_candidate_reproducibility_pending` because the uploaded archive does not include matching prediction-level evidence for those seeded claims.
- Updated seed metadata in existing databases as well as fresh databases: the evidence-status and limitation notes refresh on startup, while stored numeric metrics are not overwritten.
- Updated seeded evaluation notes to explicitly state where matching per-sample prediction/evaluation evidence is absent from the archive and results need reproduction before independent verification.

### Frontend language and report safety

- Reworded the main workbench, screening summaries, DR cards, sample-case labels, PDFs and case exports to describe model scores/categories as research screening outputs rather than diagnoses or definitive referral decisions.
- Removed fixed vCDR “typical/borderline/elevated” interpretation from the clinical impression and PDF report; vCDR is shown as a segmentation-derived research measurement.
- Added clear notes that a score below a configured threshold does not rule out disease and that qualified professional interpretation is required.
- Escaped stored case and report strings before inserting them into the generated case-summary HTML.
- Fixed an invalid `className` attribute in generated HTML.

### Deployment and repository hygiene

- Corrected `.gitignore` from the unanchored `data/` pattern to `/data/`, so a root-level local data folder remains ignored while `src/data/` source code is no longer accidentally ignored.
- Added deployment preflight import checks for the required `src.data` package.
- Updated Docker and Modal package lists to include the PostgreSQL driver; added the required experiment modules to Docker images.
- Made Docker Compose use production settings by default and pass through API-key/public-demo configuration.
- Updated Modal configuration to require production settings and trusted CORS origin.
- Added `docs/PRODUCTION_HARDENING.md` and `docs/REPOSITORY_COMPLETENESS.md`.
- Expanded CI to run the `tests` and `backend/tests` suites instead of only a narrow subset.

## Verification performed

| Check | Result | Notes |
|---|---|---|
| Python `compileall` | Passed | `backend`, `src`, `scripts`, `experiments` |
| Targeted Phase 4 backend tests | **10 passed** | Because this archive omits `src/data/`, a temporary import-only shim was created solely while running these route/repository tests, then removed. The shim functions deliberately raise if real preprocessing is invoked; these 10 tests do not execute image preprocessing or model inference. |
| Repository smoke test | Passed | Bilateral eye reports preserved; expired case deleted. |
| Empty checkpoint audit smoke test | Passed | Empty checkpoint scan correctly reports `all_verified=false`. |
| TypeScript syntax parse | Passed | Nine changed `.ts`/`.tsx` files parsed with the installed TypeScript compiler API. This is syntax parsing, not full type-checking. |
| Frontend `npm run build` | **Not verified** | The dependency install in the working container was incomplete; TypeScript could not find React and other type definitions. |
| Full backend/model tests | **Blocked** | `src/data/` is absent from the uploaded archive and is imported by the API/model code. |
| Docker image build / live inference | **Not run** | The source-package omission blocks the required import check; model weight files are also not included in the archive. |

## Blocking item — restore the original `src/data/` package

The uploaded archive does not contain `src/data/`, but the project imports these first-party modules in its inference, model, training, evaluation and testing code:

- `src/data/preprocessing.py`
- `src/data/validation.py`
- `src/data/augmentations.py`
- `src/data/dataset.py`
- `src/data/registry.py`
- `src/data/splits.py`

These are project source modules, not downloaded datasets. They cannot safely be recreated from import names: preprocessing and split/duplicate logic directly affect reproducibility and leakage prevention.

The archive's previous `.gitignore` contained the unanchored `data/` rule, which also matches `src/data/`. The patch changes this to `/data/`. Restore the original folder from the development machine where it exists, then add and commit it:

```bash
git status --short --ignored src/data
# Restore/copy the original src/data folder if it is missing locally.
git add src/data .gitignore
python -c "from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb; from src.data.validation import compute_basic_image_quality"
pytest -v tests backend/tests
cd frontend && npm ci && npm run build
```

Do not deploy the API or treat this patch as a finished release until the import check, complete test suites and frontend build pass. Configure a real API key and durable PostgreSQL before handling any sensitive case data. Do not upload identifiable health information to this research prototype.

## Deliberately not changed

- No model weights were retrained or modified.
- No benchmark values were invented or recalculated.
- No missing preprocessing, duplicate-audit or split implementation was fabricated.
- No claim of clinical validation, diagnosis performance or production readiness was added.
