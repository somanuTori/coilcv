"""Extract keyframes from linked video metadata.

Usage:
    python src/data/extract_keyframes.py --metadata data/metadata/test_log_linked.csv --output-root data/frames/selected_keyframes --frames-per-video 7
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import pandas as pd
import numpy as np

from src.utils.video_io import open_video


def extract_for_video(video_path: Path, video_id: str, output_root: Path, n_frames: int) -> int:
    cap = open_video(str(video_path))
    if not cap.isOpened():
        return 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count <= 0:
        cap.release()
        return 0
    indices = np.linspace(0, frame_count - 1, num=n_frames, dtype=int)
    out_dir = output_root / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        out_path = out_dir / f"frame_{idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved += 1
    cap.release()
    return saved


def extract(metadata_path: Path, output_root: Path, n_frames: int) -> pd.DataFrame:
    meta = pd.read_csv(metadata_path)
    rows = []
    for _, row in meta.iterrows():
        video_id = str(row.get("video_id", "unknown"))
        file_path = str(row.get("file_path", ""))
        if not file_path or file_path.lower() == "nan":
            rows.append({"video_id": video_id, "saved_frames": 0, "status": "missing_file_path"})
            continue
        saved = extract_for_video(Path(file_path), video_id, output_root, n_frames)
        rows.append({"video_id": video_id, "saved_frames": saved, "status": "ok" if saved else "failed"})
    summary = pd.DataFrame(rows)
    summary_path = output_root.parent.parent / "metadata" / "keyframe_extraction_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output-root", default=Path("data/frames/selected_keyframes"), type=Path)
    parser.add_argument("--frames-per-video", default=7, type=int)
    args = parser.parse_args()
    df = extract(args.metadata, args.output_root, args.frames_per_video)
    print(f"Keyframe extraction complete. Videos processed: {len(df)}")

if __name__ == "__main__":
    main()
