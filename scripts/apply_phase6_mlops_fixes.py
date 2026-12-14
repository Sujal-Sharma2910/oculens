#!/usr/bin/env python3
"""Apply Phase 6 MLOps & API error-order fix (ensures ImageValidationError precedes ValueError)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(".").resolve()


def main() -> None:
    p = ROOT / "backend/app/api/routes.py"
    src = p.read_text(encoding="utf-8")
    old = """    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc"""
    new = """    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc"""
    if old in src:
        p.write_text(src.replace(old, new, 1), encoding="utf-8")
        print("[PATCHED] backend/app/api/routes.py (ImageValidationError priority)")
    else:
        print("[SKIP] backend/app/api/routes.py exception order already clean.")


if __name__ == "__main__":
    main()
