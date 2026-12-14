#!/usr/bin/env python3
"""
OcuLens AI v5.1 — 1-Click Sample Retinal Cases Setup & Patcher.

1. Copies 3 real public clinical fundus scans (Grade 0 Normal, Grade 2 Moderate NPDR
   IDRiD_009, and Grade 4 Proliferative DR) from your local IDRiD/Messidor-2 lockbox
   into frontend/public/samples/ as lightweight 768px JPEGs (~55 KB each).
2. Patches frontend/src/App.tsx to render the 1-Click Sample Cases strip right below
   the upload controls so visitors can run a full multi-disease analysis in 1 click.
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    alt = ROOT / raw
    return alt


def populate_samples() -> None:
    out_dir = ROOT / "frontend/public/samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_grade: dict[int, list[Path]] = {0: [], 2: [], 4: [], 3: []}
    idrid_009: Path | None = None

    for csv_name in ["idrid_lockbox.csv", "messidor2_lockbox.csv"]:
        csv_path = ROOT / "experiments/exp006/artifacts" / csv_name
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                g_str = row.get("grade") or row.get("label") or row.get("icdr_grade")
                p_str = row.get("image_path") or row.get("path")
                if g_str is None or not p_str:
                    continue
                try:
                    g = int(float(g_str))
                except ValueError:
                    continue
                img_p = _resolve_path(p_str)
                if not img_p.exists():
                    continue
                if "IDRiD_009" in img_p.name:
                    idrid_009 = img_p
                if g in rows_by_grade:
                    rows_by_grade[g].append(img_p)

    picks = {
        "sample_normal.jpg": rows_by_grade[0][0] if rows_by_grade[0] else None,
        "sample_moderate_dr.jpg": idrid_009 or (rows_by_grade[2][0] if rows_by_grade[2] else None),
        "sample_severe_dr.jpg": (
            rows_by_grade[4][0]
            if rows_by_grade[4]
            else (rows_by_grade[3][0] if rows_by_grade[3] else None)
        ),
    }

    for fname, src in picks.items():
        dst = out_dir / fname
        if src is not None and src.exists():
            with Image.open(src) as im:
                im = im.convert("RGB")
                im.thumbnail((768, 768), Image.Resampling.LANCZOS)
                im.save(dst, format="JPEG", quality=88, optimize=True)
            print(f"[SAMPLE] {fname} <- {src.name} ({dst.stat().st_size // 1024} KB)")
        else:
            print(f"[WARN] Could not auto-locate source for {fname}; place a fundus JPEG at {dst}")


def patch_app_tsx() -> None:
    p = ROOT / "frontend/src/App.tsx"
    src = p.read_text(encoding="utf-8")

    if "SampleCasesStrip" in src:
        print("[SKIP] frontend/src/App.tsx already includes SampleCasesStrip.")
        return

    imp_anchor = 'import { RiskRing } from "./components/RiskRing";'
    assert imp_anchor in src, "Missing RiskRing import in App.tsx"
    src = src.replace(
        imp_anchor,
        imp_anchor + '\nimport { SampleCasesStrip, type SampleCase } from "./components/SampleCasesStrip";',
        1,
    )

    # Add handleLoadSample right after runAnalysis
    run_end = """      setAnalyzeError(err instanceof Error ? err.message : "Analysis request failed.");
    } finally {
      setAnalyzing(false);
    }
  };"""
    assert run_end in src, "Could not locate runAnalysis end in App.tsx"
    sample_handler = run_end + """

  const handleLoadSample = async (sample: SampleCase) => {
    setAnalyzeError(null);
    setAnalyzing(true);
    setCaseId(sample.caseId);
    setLaterality(sample.eye);
    try {
      const resp = await fetch(sample.fileUrl);
      if (!resp.ok) throw new Error(`Sample scan unavailable (${resp.status}).`);
      const blob = await resp.blob();
      const file = new File([blob], sample.fileName, { type: "image/jpeg" });
      setSelectedFile(file);
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
      setLocalPreviewUrl(URL.createObjectURL(file));

      const res = await apiClient.analyzeFundus(file, {
        threshold,
        useTta,
        includeGradcam,
        includeSegmentation,
      });
      setAnalysis(res);
      if (res.segmentation?.overlay_png_base64) {
        setActiveLayer("od_oc_overlay");
      } else if (res.screening?.gradcam?.overlay_png_base64) {
        setActiveLayer("gradcam");
      } else {
        setActiveLayer("original");
      }
      void refreshCore();
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : "Failed to load sample scan.");
    } finally {
      setAnalyzing(false);
    }
  };"""
    src = src.replace(run_end, sample_handler, 1)

    # Render SampleCasesStrip right below Advanced Screening Controls accordion
    anchor_strip = """                  </details>
                </div>"""
    assert anchor_strip in src, "Could not locate Advanced Screening Controls closing in App.tsx"
    src = src.replace(
        anchor_strip,
        anchor_strip + '\n\n                <SampleCasesStrip disabled={analyzing} onSelectSample={handleLoadSample} />',
        1,
    )

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] frontend/src/App.tsx (added 1-Click Sample Retinal Scans)")


def main() -> None:
    populate_samples()
    patch_app_tsx()
    print("\n[OK] OcuLens AI v5.1 1-Click Sample Cases ready.")


if __name__ == "__main__":
    main()
