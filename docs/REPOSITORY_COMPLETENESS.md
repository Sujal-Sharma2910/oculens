# Repository completeness check

## Blocking source files missing from the uploaded archive

The uploaded source archive does not contain `src/data/`, but multiple runtime, training, evaluation and test modules import it. This prevents backend imports and model inference from starting. The missing package is not a dataset folder; it is first-party Python source code.

The source references at least these modules:

- `src/data/preprocessing.py` — `PreprocessConfig`, fundus preprocessing and model tensor conversion
- `src/data/validation.py` — image quality, perceptual hash and duplicate-audit helpers
- `src/data/augmentations.py` — augmentation policy and fundus-safe augmentation
- `src/data/dataset.py` — dataset classes, manifest loading and balanced samplers
- `src/data/registry.py` — dataset registry and experiment-config validation
- `src/data/splits.py` — leakage-aware split and identifier-coverage utilities

These modules are referenced by `backend/app/ml/model_manager.py`, `backend/app/services/inference_service.py`, training scripts, evaluation scripts and existing tests. They cannot be recreated faithfully from the names of their imports; in particular, the split/duplicate-audit code is part of the scientific integrity of the project. Restore the original files from the working source tree and commit them.

## `.gitignore` correction applied

The previous `.gitignore` used the unanchored pattern `data/`, which also ignores directories named `data` under `src/`. It has been changed to `/data/`, which ignores only the root-level local dataset directory and allows `src/data/` source files to be committed.

## Required verification after restoring `src/data/`

From the repository root, run:

```bash
python -c "from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb; from src.data.validation import compute_basic_image_quality"
python -m compileall -q backend src scripts experiments
pytest -v tests backend/tests
cd frontend && npm ci && npm run build
```

Do not deploy the API until the import smoke test and full backend test suite pass.
