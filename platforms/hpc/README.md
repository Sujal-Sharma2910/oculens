# OcuLens AI v3.3.10 — MANIT HPC (PBS) setup and execution

> **Research prototype only.** OcuLens is not a clinically validated diagnostic system.

This is the MANIT-specific HPC path. The linked AstraGuard-LandClassifier repository documents a PBS workflow using `qsub`/`qstat`, a CPU `long` queue for setup/data acquisition, and GPU queues `dgx` or `max_dgx`. Its example training request is one GPU, 12 CPU cores, 24 GB RAM and 24 hours; these are documented template defaults, not a guarantee of current capacity. The repository documents `gpu2` as the default host for `dgx`; confirm current availability and local cluster instructions before relying on that value.

**Do not use the Slurm submission scripts on MANIT.** The existing `slurm_*.sbatch` and `submit_slurm.sh` files are retained for portability to other clusters only.

## 1. Upload and unpack the source code

Run on your local machine, substituting your MANIT username if required:

```bash
scp OcuLens-AI-v3.3.10-MANIT-PBS.zip <username>@hpc.manit.ac.in:~/projects/
ssh <username>@hpc.manit.ac.in
mkdir -p "$HOME/projects"
cd "$HOME/projects"
unzip OcuLens-AI-v3.3.10-MANIT-PBS.zip
cd OcuLens-AI
```

If MANIT has provided a different login hostname or transfer route, follow the institution's current instructions.

## 2. Prepare user-space Python environment

No root access or Docker is required. Use a user-owned environment. The supplied `environment.yml` installs the non-PyTorch packages; PyTorch must match the CUDA driver/runtime available on the allocated GPU nodes.

```bash
module avail 2>&1 | head -80
# Load only modules confirmed by MANIT support/documentation; module names are not assumed here.
conda env create -f platforms/hpc/environment.yml
conda activate oculens-hpc
python -m pip install --upgrade pip
# Install/select a PyTorch build compatible with the CUDA stack MANIT actually provides.
# Do not copy a CUDA version from another cluster or install a CPU-only wheel for GPU training.
export PYTHON_BIN="$(command -v python)"
export OCULENS_PROJECT_ROOT="$(pwd)"
```

Check the active stack before submitting GPU work:

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
bash platforms/hpc/setup_env.sh
```

The `setup_env.sh` helper preserves an existing PyTorch install and reports if it is missing. It does not choose a PyTorch wheel or module on your behalf.

## 3. Persistent storage layout

Defaults are user-space paths and can be overridden:

```text
$HOME/OcuLens-AI-data/
  chaksu/       Train.zip, Test.zip, download manifest
  manifests/    train/validation and official-test manifests
  checkpoints/  best and latest recoverable checkpoints
  logs/         PBS logs and experiment ledger
  reports/      smoke-test and evaluation JSON/visualizations
```

`$TMPDIR` is node-local scratch for temporary work only. Important datasets, manifests, checkpoints, logs and reports remain under persistent `$HOME/OcuLens-AI-data` by default. Check MANIT quota and storage policy before downloading: Chákṣu needs about 10.56 GiB compressed plus a safety margin; full extraction is estimated around 230 GB and is not done by these scripts.

Override the persistent root before submission:

```bash
export OCULENS_MANIT_DATA_ROOT="$HOME/OcuLens-AI-data"
```

## 4. Acquire and prepare Chákṣu using the CPU `long` queue

The project ZIP does **not** contain raw dataset files. Submit the dedicated CPU job from the login node:

```bash
export DOWNLOAD_CHAKSU=1
bash platforms/hpc/submit_setup_and_download.sh
```

The template request follows the linked MANIT workflow: `long`, 8 CPUs, 32 GB RAM, up to 24 hours. Use `DRY_RUN=1` to print the proposed `qsub` command without submitting:

```bash
DRY_RUN=1 bash platforms/hpc/submit_setup_and_download.sh
```

The job downloads and checksums `Train.zip` and `Test.zip`, then generates:
- `manifests/chaksu_train_val.csv` from official Train only;
- `manifests/chaksu_official_test.csv` from official Test only.

If compute-node internet access is restricted, transfer the archives using a cluster-approved route first. Then set `DOWNLOAD_CHAKSU=0`; the setup job verifies the existing files and creates the manifests without downloading. Do not bypass institutional transfer or data-storage policy.

Monitor the queue and job logs with `qstat -u "$USER"` and the persistent log under `$HOME/OcuLens-AI-data/logs/`.

## 5. Run the real CUDA smoke test on a GPU queue

```bash
DRY_RUN=1 bash platforms/hpc/submit_gpu_smoke.sh
bash platforms/hpc/submit_gpu_smoke.sh
```

Defaults mirror the repo's example: `dgx`, one GPU, 4 CPUs, 16 GB RAM, 15 minutes, and `gpu2` host preference for `dgx`. Set `GPU_QUEUE=max_dgx` to use the alternative documented queue; clear or override `PBS_HOST` if the MANIT queue policy says otherwise.

The PBS script checks `nvidia-smi`, initializes CUDA, records the actual GPU model/VRAM and runs the U-Net forward/loss/backward/optimizer/checkpoint-reload smoke test. A status of `NOT_EXECUTED` is not a pass; the PBS wrapper exits before training if CUDA is unavailable.

## 6. Submit optic-disc/optic-cup segmentation training

Start with a short benchmark, not a full long run:

```bash
OCULENS_EPOCHS=1 OCULENS_BATCH_SIZE=4 DRY_RUN=1 bash platforms/hpc/submit_training.sh
OCULENS_EPOCHS=1 OCULENS_BATCH_SIZE=4 bash platforms/hpc/submit_training.sh
```

After confirming throughput, GPU memory, loader performance and checkpoint writes, choose the next run settings. Defaults follow the documented example resource request: `dgx`, one GPU, 12 CPUs, 24 GB RAM, 24 hours, host preference `gpu2`.

```bash
# Example alternative GPU queue
GPU_QUEUE=max_dgx DRY_RUN=1 bash platforms/hpc/submit_training.sh

# Resume latest completed-epoch checkpoint (default behavior)
OCULENS_RESUME=1 bash platforms/hpc/submit_training.sh
```

Environment controls include `GPU_QUEUE`, `PBS_HOST`, `PBS_NCPUS`, `PBS_MEM`, `PBS_WALLTIME`, `OCULENS_EPOCHS`, `OCULENS_BATCH_SIZE`, `OCULENS_NUM_WORKERS`, `OCULENS_IMAGE_SIZE`, `OCULENS_SEED`, and `OCULENS_RESUME`. Queue names, node/host names, scheduler syntax and resource values must be checked against current MANIT policy; no account ID is assumed.

The trainer requires CUDA in this MANIT GPU path and does not silently switch to CPU. Checkpoints are kept on persistent storage. When a signal reaches the Python process mid-epoch, the incomplete epoch is discarded and the last completed epoch checkpoint is retained; partially updated weights are never saved under a stale epoch number. If PBS terminates a process without a catchable signal, the last complete epoch checkpoint remains durable. Resume by submitting another PBS job with `OCULENS_RESUME=1`.

## 7. Official test evaluation

After selecting a checkpoint using internal validation only, run the untouched official test manifest exactly once for final independent evaluation:

```bash
python scripts/evaluate_chaksu_official_test.py \
  --test-manifest "$HOME/OcuLens-AI-data/manifests/chaksu_official_test.csv" \
  --checkpoint "$HOME/OcuLens-AI-data/checkpoints/od_oc_unet_chaksu_best.pt" \
  --base-dir "$HOME/OcuLens-AI-data/chaksu" \
  --output-json "$HOME/OcuLens-AI-data/reports/chaksu_official_test_metrics.json" \
  --visualization-dir "$HOME/OcuLens-AI-data/reports/chaksu_official_test_visualizations"
```

This evaluation script refuses any manifest containing non-test rows and reports per-structure Dice, IoU, precision and recall. Do not run it during checkpoint selection or tune hyperparameters against the official test results.

## 8. Diagnostics and unknown cluster settings

```bash
python platforms/hpc/detect_environment.py
qstat -u "$USER"
```

This code does not assume GPU model, CUDA version, environment module names, personal quota, `max_dgx` availability, or current queue load. Obtain those details from MANIT's current HPC documentation/support. Do not invent queue/account names or copy module names from another institution.
