"""Interactive ROI selector for a keyframe.

Usage:
    python src/vision/roi_selector.py --image data/frames/selected_keyframes/CW_D01_T01_001/frame_000000.jpg --video-id CW_D01_T01_001 --output data/annotations/roi_annotations.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--output", default=Path("data/annotations/roi_annotations.csv"), type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)

    roi = cv2.selectROI("Select ROI and press ENTER", image, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    x, y, w, h = [int(v) for v in roi]

    row = pd.DataFrame([{
        "video_id": args.video_id,
        "roi_x": x, "roi_y": y, "roi_w": w, "roi_h": h,
        "roi_type": "manual",
        "comment": "selected from keyframe"
    }])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        old = pd.read_csv(args.output)
        out = pd.concat([old, row], ignore_index=True)
    else:
        out = row
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved ROI for {args.video_id}: x={x}, y={y}, w={w}, h={h}")

if __name__ == "__main__":
    main()
