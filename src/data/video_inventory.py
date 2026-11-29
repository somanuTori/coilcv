"""Create inventory of all video files.

Usage:
    python src/data/video_inventory.py --video-root data/raw_videos --output data/metadata/video_inventory.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import pandas as pd

from src.utils.video_io import open_video

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}


def inspect_video(path: Path, root: Path) -> dict:
    cap = open_video(str(path))
    if not cap.isOpened():
        return {
            "video_name": path.name, "file_path": str(path), "relative_path": str(path.relative_to(root)),
            "readable": False, "width": None, "height": None, "fps": None, "frame_count": None,
            "duration_s": None, "format": path.suffix.lower().replace('.', '')
        }
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps > 0 else None
    cap.release()
    return {
        "video_name": path.name, "file_path": str(path), "relative_path": str(path.relative_to(root)),
        "readable": True, "width": width, "height": height, "fps": round(fps, 3),
        "frame_count": frame_count, "duration_s": round(duration, 3) if duration else None,
        "format": path.suffix.lower().replace('.', '')
    }


def build_inventory(video_root: Path, output: Path) -> pd.DataFrame:
    files = sorted([p for p in video_root.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS])
    rows = [inspect_video(p, video_root) for p in files]
    df = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", default=Path("data/raw_videos"), type=Path)
    parser.add_argument("--output", default=Path("data/metadata/video_inventory.csv"), type=Path)
    args = parser.parse_args()
    df = build_inventory(args.video_root, args.output)
    print(f"Saved inventory: {args.output}")
    print(f"Videos found: {len(df)}")

if __name__ == "__main__":
    main()
