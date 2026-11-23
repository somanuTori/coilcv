"""Link standardized test log with video inventory by video_name.

Usage:
    python src/data/link_metadata.py --log data/metadata/test_log_standardized.csv --inventory data/metadata/video_inventory.csv --output data/metadata/test_log_linked.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def link(log_path: Path, inventory_path: Path, output_path: Path) -> pd.DataFrame:
    log = pd.read_csv(log_path)
    inv = pd.read_csv(inventory_path)

    log["video_name_norm"] = log["video_name"].astype(str).str.strip().str.lower()
    inv["video_name_norm"] = inv["video_name"].astype(str).str.strip().str.lower()

    keep_cols = ["video_name_norm", "file_path", "relative_path", "readable", "width", "height", "fps", "frame_count", "duration_s", "format"]
    linked = log.merge(inv[keep_cols], on="video_name_norm", how="left", suffixes=("", "_detected"))

    # Prefer detected values if original metadata is empty.
    for col in ["file_path", "fps", "format"]:
        det = f"{col}_detected"
        if det in linked.columns:
            linked[col] = linked[col].where(linked[col].notna() & (linked[col].astype(str) != ""), linked[det])
            linked = linked.drop(columns=[det])

    linked["video_found"] = linked["file_path"].notna()
    linked = linked.drop(columns=["video_name_norm"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    linked.to_csv(output_path, index=False, encoding="utf-8-sig")
    return linked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/metadata/test_log_linked.csv"), type=Path)
    args = parser.parse_args()
    df = link(args.log, args.inventory, args.output)
    print(f"Saved linked metadata: {args.output}")
    print(f"Rows: {len(df)}; videos found: {int(df['video_found'].sum())}")

if __name__ == "__main__":
    main()
