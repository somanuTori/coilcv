"""Rank videos after manual quality assessment.

Usage:
    python src/data/select_best_videos.py --metadata data/metadata/test_log_linked.csv --output outputs/tables/best_video_candidates.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

QUALITY_SCORE = {"good": 3, "usable": 2, "bad": 0, "": 1}
LEVEL_SCORE = {"low": 3, "medium": 2, "high": 0, "": 1}
CONTRAST_SCORE = {"high": 3, "medium": 2, "low": 0, "": 1}


def score_row(row: pd.Series) -> float:
    q = QUALITY_SCORE.get(str(row.get("visual_quality", "")).lower(), 1)
    glare = LEVEL_SCORE.get(str(row.get("glare_level", "")).lower(), 1)
    blur = LEVEL_SCORE.get(str(row.get("blur_level", "")).lower(), 1)
    contrast = CONTRAST_SCORE.get(str(row.get("contrast_level", "")).lower(), 1)
    return q + glare + blur + contrast


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output", default=Path("outputs/tables/best_video_candidates.csv"), type=Path)
    args = parser.parse_args()
    df = pd.read_csv(args.metadata)
    df["manual_score"] = df.apply(score_row, axis=1)
    df = df.sort_values("manual_score", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved ranked candidates: {args.output}")

if __name__ == "__main__":
    main()
