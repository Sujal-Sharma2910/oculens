"""
OcuLens AI — Lightweight Idempotent Database Schema Migrations.

Supports both SQLite (dev/CI/Modal) and PostgreSQL (production/Docker) via
an explicit `schema_migrations` tracking table.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, List, Tuple


def _migration_001_cases_table(cur, is_postgres: bool) -> None:
    pk = "SERIAL PRIMARY KEY" if is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS screening_cases (
            id {pk},
            case_id TEXT UNIQUE NOT NULL,
            eye_laterality TEXT NOT NULL DEFAULT 'Unspecified',
            status TEXT NOT NULL DEFAULT 'open',
            clinical_notes TEXT NOT NULL DEFAULT '',
            latest_request_id TEXT,
            quality_grade TEXT,
            glaucoma_probability REAL,
            dr_grade_label TEXT,
            requires_human_review INTEGER NOT NULL DEFAULT 0,
            report_snapshot_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        )
        """
    )


MIGRATIONS: List[Tuple[str, Callable]] = [
    ("001_screening_cases", _migration_001_cases_table),
]


def run_migrations(conn, is_postgres: bool) -> List[str]:
    """Apply any pending schema migrations and return newly applied migration IDs."""
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """
    )
    cur.execute("SELECT version FROM schema_migrations")
    rows = cur.fetchall()
    applied = {r["version"] if isinstance(r, dict) else r[0] for r in rows}

    newly_applied: List[str] = []
    now = datetime.now(timezone.utc).isoformat()
    ph = "%s" if is_postgres else "?"

    for version, fn in MIGRATIONS:
        if version not in applied:
            fn(cur, is_postgres)
            cur.execute(
                f"INSERT INTO schema_migrations (version, applied_at) VALUES ({ph}, {ph})",
                (version, now),
            )
            newly_applied.append(version)

    conn.commit()
    return newly_applied
