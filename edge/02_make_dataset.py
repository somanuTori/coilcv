"""Step 2 of the YOLO edge branch: build a YOLO dataset from what coilcv already measured (no hand labelling).

Classes
  0 wire    the contact point where the free wire span meets the coil (coilcv `wire_x_coil` at the band top),
            a WIRE_BOX_PX square around it. Its centre is the measurement; lag = wire x - nozzle x, as in coilcv.
  1 nozzle  the brass wire guide: extent of its yellow pixels below the wire band (same colour rule as coilcv).

Sources
  lab        the three recordings of the experimental stage, coilcv per-frame tracks (results/experiments/*/wire_track_*.csv).
             The test video T02_15cm_003 is never seen. Default: train T06_15cm_001 + first 75 % of T07_15cm_001,
             val the last 25 % of T07_15cm_001 (--train-videos / --val-tail change it).
  synthetic  videos from src/synthetic/winding_sim.py with exact ground truth: other k, blur, noise, glare, stalls.

Each image is the ROI crop at native resolution (wire band + nozzle, at most 320 px wide), so the 2 px wire is not
downscaled further. Frames where coilcv lost the wire or the nozzle are dropped.

Run:  .venv-edge/bin/python edge/02_make_dataset.py [--every 10]
Out:  data/processed/yolo_wire/{images,labels}/{train,val,test}, dataset.yaml, frames.csv (per image: source,
      frame, wire/nozzle x, lag defect flag)
      results/edge/dataset_summary.csv, dataset_contact_sheet.jpg
"""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.synthetic.winding_sim import SimConfig, write_outputs  # noqa: E402

DS = ROOT / "data" / "processed" / "yolo_wire"
RES = ROOT / "results" / "edge"
SYN = ROOT / "data" / "processed" / "synthetic_yolo"
CLASSES = ["wire", "nozzle"]
WIRE_BOX_PX = 16          # contact point box: ~1.8 mm at k = 0.11 mm/px; above the 8 px stride of the detector
CROP_W = 320              # max crop width; the decision input size of step 1
ABOVE, BELOW = 60, 30     # px of context above the wire band and below the nozzle band

# Lab split (video file and ROI come from results/experiments/setup.csv). The test video is never seen.
# Default: train T06 + the first 75 % of T07, val the last 25 % of T07 (time split), test T02.
# Baseline of the first run: --train-videos T06_15cm_001 (then the whole T07 is val).
LAB_VIDEOS = ["T06_15cm_001", "T07_15cm_001", "T02_15cm_003"]
TEST_VIDEO = "T02_15cm_003"
VAL_VIDEO = "T07_15cm_001"

# synthetic runs: lab-like slot (55 turns of 0.2 mm), different k / optics; stalls give displacement defects
SYNTH = [
    ("syn_k050", "train", dict(k_mm_per_px=0.05, blur_px=0.8, noise=3, glare=0.6, seed=1, stalls=[(5.0, 1.0)])),
    ("syn_k080", "train", dict(k_mm_per_px=0.08, blur_px=1.0, noise=5, glare=0.9, seed=2, stalls=[(8.0, 1.5)])),
    ("syn_k110", "train", dict(k_mm_per_px=0.11, blur_px=0.6, noise=4, glare=0.4, seed=3, stalls=[(14.0, 1.2)])),
    ("syn_k100_val", "val", dict(k_mm_per_px=0.10, blur_px=0.9, noise=4, glare=0.7, seed=4, stalls=[(9.0, 1.2)])),
    ("syn_k115_test", "test", dict(k_mm_per_px=0.115, blur_px=0.8, noise=4, glare=0.6, seed=5, stalls=[(6.0, 1.5)])),
]
SYN_COMMON = dict(turns_per_layer=55, layers=2, rpm=300.0)


@dataclass
class Item:
    img: np.ndarray
    boxes: list            # (cls, x0, y0, x1, y1) in crop px
    meta: dict


# ------------------------------------------------------------------ helpers

def yellow_box(bgr: np.ndarray, min_pixels: int = 50) -> tuple[float, float, float, float] | None:
    """Bounding box of the brass nozzle: yellow, saturated pixels (the coilcv nozzle colour rule)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (h > 15) & (h < 40) & (s > 90) & (v > 90)
    if mask.sum() < min_pixels:
        return None
    # largest connected yellow blob = the nozzle (drops brass glints on the fixture and the flanges)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[j, cv2.CC_STAT_AREA] < min_pixels:
        return None
    x, y, w, h = stats[j, :4]
    # side light leaves one half of the cone in shadow (not yellow): make the box symmetric about the tip,
    # the topmost point of the blob, where the wire leaves the nozzle
    blob = lab == j
    top = blob[y:y + 4]
    tip_x = float(np.nonzero(top)[1].mean())
    hw = max(tip_x - x, x + w - tip_x)
    return tip_x - hw, float(y), tip_x + hw, float(y + h)


# The coilcv tracks of the lab videos were made with OpenCV 4.6, which turns iPhone clips with rotation
# metadata 90 deg counter-clockwise; OpenCV >= 4.8 turns them clockwise (frames differ by 180 deg).
# Read the raw frame and rotate it like OpenCV 4.6 so the pixels match the coilcv coordinates.
COILCV_ROTATION = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


def frames_at(video: Path, idx: set[int], coilcv_orientation: bool = False):
    cap = cv2.VideoCapture(str(video))
    rot = None
    if coilcv_orientation:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        rot = COILCV_ROTATION.get(int(cap.get(cv2.CAP_PROP_ORIENTATION_META)))
    last = max(idx)
    i = 0
    while i <= last:
        if i in idx:
            ok, f = cap.read()
            if not ok:
                break
            yield i, (cv2.rotate(f, rot) if rot is not None else f)
        elif not cap.grab():
            break
        i += 1
    cap.release()


def yolo_line(cls: int, box, w: int, h: int) -> str:
    x0, y0, x1, y1 = (float(np.clip(v, 0, lim)) for v, lim in zip(box, (w, h, w, h)))
    return f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def wire_box(x: float, y: float) -> tuple[float, float, float, float]:
    r = WIRE_BOX_PX / 2
    return x - r, y - r, x + r, y + r


def crop_window(width: int, x_center: float, y_top: int, y_bot: int) -> tuple[int, int, int, int]:
    w = min(width, CROP_W)
    x0 = int(round(min(max(x_center - w / 2, 0), width - w)))
    return x0, y_top, x0 + w, y_bot


# ------------------------------------------------------------------ lab videos

def lab_items(video_id: str, setup: pd.DataFrame, every: int, videos_dir: Path):
    s = setup.set_index("video_id").loc[video_id]
    video = videos_dir / s.video_file
    by0, by1 = map(int, str(s.band_y).split())
    ny0, ny1 = map(int, str(s.nozzle_band_y).split())
    bx0 = int(str(s.band_x).split()[0]) if isinstance(s.band_x, str) and s.band_x.strip() else 0
    tr = pd.read_csv(ROOT / "results" / "experiments" / video_id / f"wire_track_{video_id}.csv", encoding="utf-8-sig")
    keep = tr[(tr.frame % every == 0) & tr.wire_x_coil.notna() & tr.nozzle_x.notna() & ~tr.flag_lost]
    dropped = int((tr.frame % every == 0).sum() - len(keep))
    keep = keep.set_index("frame")
    y_top, y_bot = max(0, by0 - ABOVE), ny1 + BELOW
    checked = []
    for i, f in frames_at(video, set(keep.index), coilcv_orientation=True):
        r = keep.loc[i]
        if len(checked) < 20:      # self-check: the nozzle colour centroid must agree with the coilcv track
            band = f[ny0:ny1, bx0:]
            hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
            m = (hsv[..., 0] > 15) & (hsv[..., 0] < 40) & (hsv[..., 1] > 90) & (hsv[..., 2] > 90)
            if m.sum() >= 50:
                checked.append(abs((m.sum(0) * np.arange(m.shape[1])).sum() / m.sum() - r.nozzle_x))
            # measured: 4-11 px in the coilcv orientation (tone mapping of newer OpenCV), 83-156 px turned 180 deg
            if len(checked) == 20 and np.median(checked) > 30:
                raise RuntimeError(f"{video_id}: frames do not match the coilcv track "
                                   f"(nozzle off by {np.median(checked):.0f} px) - check the video orientation")
        # coilcv x values are relative to band_x[0]
        full_w = f.shape[1] - bx0
        wx, nx = r.wire_x_coil, r.nozzle_x
        cx0, cy0, cx1, cy1 = crop_window(full_w, (wx + nx) / 2, y_top, y_bot)
        crop = np.ascontiguousarray(f[cy0:cy1, bx0 + cx0:bx0 + cx1])
        nb = yellow_box(crop[by1 - cy0:])             # nozzle: below the wire band only (copper coil is above)
        if nb is None:
            dropped += 1
            continue
        nb = (nb[0], nb[1] + by1 - cy0, nb[2], nb[3] + by1 - cy0)
        boxes = [(0, *wire_box(wx - cx0, by0 - cy0)), (1, *nb)]
        yield Item(crop, boxes, {"source": video_id, "frame": i, "time_s": round(r.time_s, 3),
                                  "wire_x": round(wx - cx0, 2), "nozzle_x": round(nx - cx0, 2),
                                  "lag_px": round(r.lag_px, 2) if pd.notna(r.lag_px) else np.nan,
                                  "defect": bool(r.flag_lag), "layer": int(r.layer)})
    yield dropped


# ------------------------------------------------------------------ synthetic videos

def synth_items(name: str, kw: dict, every: int):
    out = SYN / name
    if not (out / "video.mp4").exists():
        write_outputs(SimConfig(**SYN_COMMON, **kw), out)
    import json
    meta = json.loads((out / "sim_meta.json").read_text())
    lay, k = meta["layout"], kw["k_mm_per_px"]
    gt = pd.read_csv(out / "ground_truth.csv")
    gt = gt[gt.frame % every == 0].set_index("frame")
    cone_h, body_w, tip = round(1.2 / k), 2.6 / k, lay["tip_y"]
    y_top, y_bot = max(0, lay["coil_bot"] - ABOVE), lay["H"]
    for i, f in frames_at(out / "video.mp4", set(gt.index)):
        r = gt.loc[i]
        wx, nx = r.x_wire_px, r.x_guide_px
        cx0, cy0, cx1, cy1 = crop_window(f.shape[1], (wx + nx) / 2, y_top, y_bot)
        crop = np.ascontiguousarray(f[cy0:cy1, cx0:cx1])
        nb = (nx - body_w / 2 - cx0, tip - cy0, nx + body_w / 2 - cx0, min(y_bot, tip + cone_h + round(1.8 / k)) - cy0)
        boxes = [(0, *wire_box(wx - cx0, lay["coil_bot"] - cy0)), (1, *nb)]
        yield Item(crop, boxes, {"source": name, "frame": i, "time_s": round(r.time_s, 3),
                                  "wire_x": round(wx - cx0, 2), "nozzle_x": round(nx - cx0, 2),
                                  "lag_px": round(wx - nx, 2), "defect": bool(r.defect), "layer": int(r.layer)})
    yield 0


# ------------------------------------------------------------------ main

def write(items, split, rows: list) -> int:
    """split: a name, or a function meta -> name (time split of one video)."""
    dropped = 0
    for it in items:
        if isinstance(it, int):
            dropped = it
            break
        split_name = split(it.meta) if callable(split) else split
        stem = f"{it.meta['source']}_{it.meta['frame']:06d}"
        h, w = it.img.shape[:2]
        cv2.imwrite(str(DS / "images" / split_name / f"{stem}.jpg"), it.img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (DS / "labels" / split_name / f"{stem}.txt").write_text(
            "\n".join(yolo_line(c, b, w, h) for c, *b in it.boxes) + "\n")
        rows.append({"image": stem, "split": split_name, "w": w, "h": h, **it.meta})
    return dropped


def contact_sheet(frames: pd.DataFrame, n: int = 30, seed: int = 0) -> None:
    per = max(2, n // frames.source.nunique())
    pick = pd.concat([g.sample(min(len(g), per), random_state=seed) for _, g in frames.groupby("source")])
    tiles = []
    for _, r in pick.iterrows():
        img = cv2.imread(str(DS / "images" / r.split / f"{r.image}.jpg"))
        h, w = img.shape[:2]
        for line in (DS / "labels" / r.split / f"{r.image}.txt").read_text().split("\n"):
            if not line:
                continue
            c, x, y, bw, bh = map(float, line.split())
            p0 = (int((x - bw / 2) * w), int((y - bh / 2) * h))
            p1 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
            cv2.rectangle(img, p0, p1, (0, 0, 255) if c == 0 else (255, 200, 0), 1)
        if r.defect:
            cv2.putText(img, "DEFECT", (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        cv2.putText(img, f"{r.source} {r.time_s:.1f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tile = np.zeros((300, 320, 3), np.uint8)
        s = min(300 / h, 320 / w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_NEAREST)
        tile[:img.shape[0], :img.shape[1]] = img
        tiles.append(tile)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(RES / "dataset_contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=10, help="take every N-th frame (60 fps -> 6 images per second)")
    ap.add_argument("--videos", type=Path, default=ROOT / "data" / "raw_videos" / "experiments")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--train-videos", nargs="+", default=["T06_15cm_001", "T07_15cm_001"])
    ap.add_argument("--val-tail", type=float, default=0.25,
                    help=f"if {VAL_VIDEO} is also a train video: the last share of it (by time) goes to val")
    args = ap.parse_args()
    assert TEST_VIDEO not in args.train_videos, "the test video must not be trained on"

    if DS.exists():
        shutil.rmtree(DS)
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (DS / sub / split).mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    setup = pd.read_csv(ROOT / "results" / "experiments" / "setup.csv", dtype=str)
    rows, dropped = [], {}
    for vid in LAB_VIDEOS:
        if vid == TEST_VIDEO:
            split = "test"
        elif vid == VAL_VIDEO and vid in args.train_videos:
            tr = pd.read_csv(ROOT / "results" / "experiments" / vid / f"wire_track_{vid}.csv", encoding="utf-8-sig")
            t_val = tr.time_s.max() * (1 - args.val_tail)
            split = lambda m, t_val=t_val: "val" if m["time_s"] >= t_val else "train"
        elif vid in args.train_videos:
            split = "train"
        else:
            split = "val"
        dropped[vid] = write(lab_items(vid, setup, args.every, args.videos), split, rows)
        print(f"{vid:16s} {sum(r['source'] == vid for r in rows):5d} images, {dropped[vid]} dropped")
    if not args.no_synthetic:
        for name, split, kw in SYNTH:
            write(synth_items(name, kw, args.every), split, rows)
            print(f"{name:16s} {sum(r['source'] == name for r in rows):5d} images")

    frames = pd.DataFrame(rows)
    frames.to_csv(DS / "frames.csv", index=False)
    summ = (frames.groupby(["source", "split"], sort=False)
            .agg(images=("image", "size"), defect_images=("defect", "sum"), t_from_s=("time_s", "min"),
                 t_to_s=("time_s", "max")).reset_index())
    summ.insert(1, "kind", ["lab" if s in LAB_VIDEOS else "synthetic" for s in summ.source])
    summ["dropped"] = [dropped.get(s, 0) for s in summ.source]
    summ.to_csv(RES / "dataset_summary.csv", index=False)
    (DS / "dataset.yaml").write_text(
        f"path: {DS}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    contact_sheet(frames)
    print(summ.groupby("split")[["images", "defect_images"]].sum().to_string())
    print(f"-> {DS / 'dataset.yaml'}\n-> {RES / 'dataset_summary.csv'}, dataset_contact_sheet.jpg")


if __name__ == "__main__":
    main()
