#!/usr/bin/env python3
"""Apply OcuLens AI v4.2 Studio Clinical Glass CSS theme to frontend/src/main.tsx."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    p = ROOT / "frontend/src/main.tsx"
    src = p.read_text(encoding="utf-8")
    imp = 'import "./styles/studio_polish.css";'
    if imp in src:
        print("[SKIP] frontend/src/main.tsx already imports studio_polish.css.")
        return

    anchor = 'import "./styles/app.css";'
    if anchor in src:
        src = src.replace(anchor, anchor + "\n" + imp, 1)
    else:
        src = imp + "\n" + src

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] frontend/src/main.tsx (enabled Studio Clinical Glass theme)")


if __name__ == "__main__":
    main()
