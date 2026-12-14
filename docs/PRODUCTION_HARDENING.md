# OcuLens AI — Production Hardening Notes

This repository is an experimental research and screening prototype, not a clinically validated diagnostic system. Do not submit real patient-identifiable information.

## Required production configuration

Set these values in the backend hosting provider's secret/environment manager (never in `frontend/.env.production`, Vite variables, or committed files):

- `OCULENS_ENV=production`
- `OCULENS_API_KEY` to a long random secret (at least 32 random bytes)
- `OCULENS_REQUIRE_API_KEY=true`
- `OCULENS_ALLOW_PUBLIC_DEMO=false`
- `OCULENS_DATABASE_URL` to a managed PostgreSQL database with backups and restricted network access
- `OCULENS_CORS_ORIGINS=https://oculens-ai.vercel.app` (add only trusted origins)
- `OCULENS_STORE_IMAGES=false`
- `OCULENS_RETENTION_DAYS=30` or a shorter approved retention period

The API key is entered by an operator in the frontend System Settings panel and is kept in the current browser session only. Do not put a shared backend key in a public Vite environment variable: all Vite variables are visible to browser users. A single shared API key provides a basic access gate, not per-user identity, authorization, or tenant isolation. Do not use it to process real patient records.

## Public demo mode

`OCULENS_ALLOW_PUBLIC_DEMO=true` deliberately bypasses missing-key rejection for a demonstration. Use only synthetic or otherwise non-sensitive data. Public demo mode is not appropriate for case records, identifiable data, or clinical use.

## Database durability

Production app startup rejects SQLite unless `OCULENS_ALLOW_EPHEMERAL_DB=true` is explicitly set. The root Dockerfile opts into SQLite at `/data` for single-instance demo containers only; mount a persistent volume at `/data` and understand that SQLite is not suitable for multi-replica deployments. Use PostgreSQL for production and concurrent deployments. The Modal deployment should receive `OCULENS_DATABASE_URL` as a secret/environment value; do not rely on `/tmp` for durable case history.

Example Modal secret (replace values; do not commit them):

```bash
modal secret create oculens-hf \
  HF_TOKEN=YOUR_HF_TOKEN \
  OCULENS_API_KEY=YOUR_LONG_RANDOM_API_KEY \
  OCULENS_DATABASE_URL='postgresql://USER:PASSWORD@HOST:5432/oculens'
```

If the secret already exists, update it in Modal's dashboard/CLI rather than creating duplicate secrets. The frontend operator enters the same API key in System Settings for the session.

## Docker Compose

Set `OCULENS_API_KEY` in the shell or an ignored `.env` file before starting production Compose. Compose uses PostgreSQL with a named persistent volume. Never commit that `.env` file.

## Checkpoints and evaluation provenance

A model registry row is metadata, not proof that a checkpoint is available or that its result can be reproduced. For every model promoted to an active/recommended status, retain the checkpoint SHA-256, training configuration, preprocessing configuration, calibration data provenance, independent test predictions, evaluation report and split/lockbox audit. Several ensemble/DR metrics in the current source archive are recorded in seed metadata but their matching per-sample evaluation artifacts are not included; reproduce those results before presenting them as independently verified.

## Bilateral case records

When an OD and OS image are analyzed against the same pseudonymous case ID, the backend stores separate `eye_reports` entries so that the second upload does not overwrite the first. Case snapshot read-modify-write updates are serialized within one API process, and the bilateral UI submits the two uploads sequentially. For multi-worker deployments, use a database-level row-lock/transaction strategy before relying on concurrent writes across worker processes. Older single-snapshot records remain readable as legacy snapshots.
