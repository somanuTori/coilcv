"""Collect the current results into thesis_pack/ (+ thesis_pack.zip) for uploading to a Claude chat/project.

Run after re-running the analysis so the pack always matches the code:
    python scripts/make_thesis_pack.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "thesis_pack"

FILES = {
    "00_START_HERE.md": ["docs/thesis_brief.md"],
    "report_experiments.md": ["results/experiments/report.md"],
    "docs": ["docs/thesis_equation_map.md", "results/experiments/DATA_GUIDE.md", "README.md", "docs/CODE_WALKTHROUGH.md"],
    "tables": ["results/experiments/summary.csv", "results/experiments/defects_across_videos.csv",
               "results/experiments/*/process_check_*.csv", "results/experiments/*/system_params_*.csv",
               "results/experiments/*/wire_events_*.csv", "outputs/tables/system_params.csv",
               "outputs/tables/k_selection.csv", "outputs/synthetic/tracker_sweep.csv",
               "outputs/synthetic/profile_sweep.csv", "data/public/lab_test_log.csv"],
    "figures": ["results/experiments/*/wire_track_*.png", "results/experiments/*/wire_overlay_*.jpg",
                "outputs/synthetic/*.png", "outputs/figures/gap_stages_*.png", "outputs/figures/wire_event_*",
                "docs/figures/fig*_uk.png"],
}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    missing = []
    for dest, patterns in FILES.items():
        for pat in patterns:
            hits = sorted(ROOT.glob(pat))
            if not hits:
                missing.append(pat)
            for src in hits:
                target = OUT / dest if dest.endswith(".md") else OUT / dest / src.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
    shutil.make_archive(str(OUT), "zip", OUT)
    n = sum(1 for p in OUT.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"{n} files, {size:.1f} MB -> {OUT} and {OUT}.zip")
    if missing:
        print("missing (re-run the analysis?):", ", ".join(missing))


if __name__ == "__main__":
    main()
