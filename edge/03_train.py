"""Step 3 of the YOLO edge branch: quick fine-tuning of the chosen detector (and the accuracy reference).

Starts from COCO-pretrained weights (downloaded once by ultralytics into data/processed/weights/) and
fine-tunes on the dataset of step 2 (data/processed/yolo_wire/dataset.yaml): train T06 + synthetic,
val T07 + synthetic. The test split (T02 + synthetic) is not touched here; step 4 evaluates on it.

Parameters (agreed in chat; change with the flags):
  imgsz 320      the coilcv ROI fits without downscaling
  epochs 30      quick training (minutes on an Apple M4 Pro, MPS)
  freeze 0       the whole network is trained
  mosaic 0       mosaic glues 4 images into one; we need the wire-to-nozzle geometry of one frame
  fliplr/flipud  0.5 each: the camera on the Pi may be mounted in another orientation than the phone
  scale 0.2      default 0.5 would shrink the 2 px wire below a pixel
  aug strong     colour / brightness jitter hsv_h 0.03, hsv_s 0.9, hsv_v 0.6 (ultralytics default 0.015 / 0.7 / 0.4):
                 the lab videos differ in lighting (side light vs ceiling lamp) and HDR tone; `--aug default`
                 reproduces the first (baseline) run

Run:  .venv-edge/bin/python edge/03_train.py                     # yolo26n and yolo11n
      .venv-edge/bin/python edge/03_train.py --models yolo26n --epochs 1 --fraction 0.1   # smoke test
Out:  results/edge/weights/<model>_wire.pt         trained weights (used by steps 4-6)
      results/edge/train_<model>/results.csv, results.png, args.yaml
      results/edge/training_summary.csv           time, best epoch, val mAP per model
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "yolo_wire" / "dataset.yaml"
WEIGHTS = ROOT / "data" / "processed" / "weights"
RUNS = ROOT / "data" / "processed" / "edge_runs"
RES = ROOT / "results" / "edge"
AUG = {"default": dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4), "strong": dict(hsv_h=0.03, hsv_s=0.9, hsv_v=0.6)}


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(model_name: str, a: argparse.Namespace) -> dict:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS / f"{model_name}.pt"))            # downloaded here on the first run
    t0 = time.time()
    model.train(data=str(DATA), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, freeze=a.freeze or None,
                mosaic=0.0, close_mosaic=0, fliplr=0.5, flipud=0.5, scale=0.2, translate=0.1,
                fraction=a.fraction, device=a.device, **AUG[a.aug], workers=4, seed=0, deterministic=True,
                project=str(RUNS), name=model_name, exist_ok=True, plots=True, verbose=False)
    minutes = (time.time() - t0) / 60
    run = RUNS / model_name
    out = RES / f"train_{model_name}"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("results.csv", "results.png", "args.yaml"):
        if (run / f).exists():
            shutil.copy(run / f, out / f)
    (RES / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "weights" / "best.pt", RES / "weights" / f"{model_name}_wire.pt")

    hist = pd.read_csv(run / "results.csv")
    hist.columns = hist.columns.str.strip()
    best = hist.loc[hist["metrics/mAP50-95(B)"].idxmax()]
    return {"model": model_name, "epochs": a.epochs, "imgsz": a.imgsz, "aug": a.aug, "device": a.device,
            "train_minutes": round(minutes, 1), "best_epoch": int(best["epoch"]),
            "val_mAP50": round(float(best["metrics/mAP50(B)"]), 3),
            "val_mAP50_95": round(float(best["metrics/mAP50-95(B)"]), 3),
            "val_precision": round(float(best["metrics/precision(B)"]), 3),
            "val_recall": round(float(best["metrics/recall(B)"]), 3),
            "weights_MB": round((RES / "weights" / f"{model_name}_wire.pt").stat().st_size / 2**20, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["yolo26n", "yolo11n"])
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--freeze", type=int, default=0, help="number of first layers to freeze (0 = none)")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the train set (smoke tests)")
    ap.add_argument("--aug", choices=list(AUG), default="strong")
    ap.add_argument("--device", default=device())
    a = ap.parse_args()
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found: run edge/02_make_dataset.py first")

    rows = [train(m, a) for m in a.models]
    df = pd.DataFrame(rows)
    if a.fraction == 1.0:
        df.to_csv(RES / "training_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
