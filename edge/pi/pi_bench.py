"""Benchmark the wire / nozzle detector on this machine (made for the Raspberry Pi 4 Model B, 4 GB).

For every model in edge/pi/models/ and 1..4 threads: runs the bench frames (real ROI crops of the unseen
lab video T02_15cm_003) through the full step the Pi does per frame (letterbox + NCNN inference + decode)
and measures:
  latency   median / p95 ms per frame, FPS = 1000 / median
  RAM       resident memory of this process after loading the model and running (MB)
  CPU       board temperature before / after, throttling flags (Raspberry Pi only)
  accuracy  wire / nozzle x vs the labels of the bench frames (px): the NCNN model on this CPU gives
            the same answers as on the training machine

Run on the Pi (see edge/pi/README.md):
    python3 edge/pi/pi_bench.py                    # -> results/edge/bench_pi.csv (bench_local.csv elsewhere)
"""
from __future__ import annotations

import argparse
import gc
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil

from ncnn_detector import Detector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def cpu_temp_c() -> float:
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return round(int(p.read_text()) / 1000, 1)
    except (OSError, ValueError):
        return float("nan")


def throttled() -> str:
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def board() -> str:
    p = Path("/proc/device-tree/model")
    try:
        return p.read_text().strip("\x00 \n")
    except OSError:
        return f"{platform.system()} {platform.machine()} {platform.processor()}".strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, help="model folders in edge/pi/models (default: all)")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--repeat", type=int, default=3, help="passes over the bench frames per setting")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    frames_dir = HERE / "bench_frames"
    labels = pd.read_csv(frames_dir / "labels.csv")
    frames = [cv2.imread(str(frames_dir / f)) for f in labels.image]
    models = a.models or sorted(p.name for p in (HERE / "models").iterdir() if (p / "model.ncnn.param").exists())
    proc = psutil.Process(os.getpid())
    rows = []
    print(f"{board()}, {psutil.cpu_count()} cores, {psutil.virtual_memory().total / 2**30:.1f} GB RAM, "
          f"{len(frames)} bench frames")
    for m in models:
        for th in a.threads:
            gc.collect()
            rss0 = proc.memory_info().rss
            det = Detector(HERE / "models" / m, threads=th)
            for f in frames[:10]:                                       # warm-up
                det(f)
            t0c = cpu_temp_c()
            lat, wire_err, noz_err, found = [], [], [], 0
            for _ in range(a.repeat):
                for f, lab in zip(frames, labels.itertuples()):
                    t = time.perf_counter()
                    r = det(f)
                    lat.append((time.perf_counter() - t) * 1000)
                    if r["wire"] is not None:
                        found += 1
                        wire_err.append(abs(r["wire"].x - lab.wire_x))
                    if r["nozzle"] is not None:
                        noz_err.append(abs(r["nozzle"].x - lab.nozzle_x))
            lat = np.array(lat)
            row = {"board": board(), "model": m, "threads": th,
                   "median_ms": round(float(np.median(lat)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
                   "fps": round(1000 / float(np.median(lat)), 1),
                   "rss_MB": round(proc.memory_info().rss / 2**20, 0),
                   "model_rss_MB": round((proc.memory_info().rss - rss0) / 2**20, 0),
                   "wire_found_%": round(100 * found / len(lat), 1),
                   "wire_err_median_px": round(float(np.median(wire_err)), 2) if wire_err else np.nan,
                   "nozzle_err_median_px": round(float(np.median(noz_err)), 2) if noz_err else np.nan,
                   "temp_start_C": t0c, "temp_end_C": cpu_temp_c(), "throttled": throttled()}
            rows.append(row)
            print(f"{m:14s} {th} threads: {row['median_ms']:6.1f} ms  {row['fps']:5.1f} fps  "
                  f"RSS {row['rss_MB']:.0f} MB  wire found {row['wire_found_%']}%  temp {row['temp_end_C']} C")
            del det
    out = a.out or ROOT / "results" / "edge" / ("bench_pi.csv" if "Raspberry Pi" in board() else "bench_local.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
