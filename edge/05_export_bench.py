"""Step 5 of the YOLO edge branch: export for the Raspberry Pi and measure speed / memory.

On the training machine (Mac):
  1. export the trained models (results/edge/weights/*_wire.pt) to NCNN -> edge/pi/models/<model>_wire/
  2. bench frames: 60 ROI crops of the unseen lab video T02_15cm_003 + their labels -> edge/pi/bench_frames/
  3. check that the NCNN model gives the same wire / nozzle x as the PyTorch model (px)
  4. run edge/pi/pi_bench.py here as a reference -> results/edge/bench_mac.csv
On the Pi (edge/pi/README.md): python3 edge/pi/pi_bench.py -> results/edge/bench_pi.csv
Then on the Mac:
  5. --report: estimate of step 1 vs measured on the Pi -> results/edge/bench_summary.md, bench_pi.png

Run:  .venv-edge/bin/python edge/05_export_bench.py            # steps 1-4
      .venv-edge/bin/python edge/05_export_bench.py --report   # step 5, after bench_pi.csv is in results/edge
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "edge"
PI = ROOT / "edge" / "pi"
DS = ROOT / "data" / "processed" / "yolo_wire"
MODELS = ["yolo11n", "yolo26n"]          # chosen model + the one ranked first by the step-1 estimate
N_FRAMES = 60


def export(m: str) -> Path:
    from ultralytics import YOLO
    tmp = ROOT / "data" / "processed" / "export"
    tmp.mkdir(parents=True, exist_ok=True)
    pt = tmp / f"{m}_wire.pt"
    shutil.copy(RES / "weights" / f"{m}_wire.pt", pt)
    out = Path(YOLO(str(pt)).export(format="ncnn", imgsz=320, device="cpu"))
    dst = PI / "models" / f"{m}_wire"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in ("model.ncnn.param", "model.ncnn.bin"):
        shutil.copy(out / f, dst / f)
    # metadata without local paths
    meta = (out / "metadata.yaml").read_text().splitlines()
    meta = [l if not l.startswith("description:") else
            f"description: {m} fine-tuned on the coilcv wire/nozzle dataset (edge/02_make_dataset.py)" for l in meta]
    meta = [l for l in meta if not l.startswith("date:")]
    (dst / "metadata.yaml").write_text("\n".join(meta) + "\n")
    return dst


def bench_frames() -> pd.DataFrame:
    frames = pd.read_csv(DS / "frames.csv")
    t = frames[(frames.split == "test") & (frames.source == "T02_15cm_003")].reset_index(drop=True)
    pick = t.iloc[np.linspace(0, len(t) - 1, N_FRAMES).round().astype(int)]
    out = PI / "bench_frames"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = []
    for r in pick.itertuples():
        shutil.copy(DS / "images" / "test" / f"{r.image}.jpg", out / f"{r.image}.jpg")
        lines = (DS / "labels" / "test" / f"{r.image}.txt").read_text().split()
        nozzle_x = float(lines[5 + 1]) * r.w                       # 2nd line: cls cx cy w h -> cx
        rows.append({"image": f"{r.image}.jpg", "time_s": r.time_s, "wire_x": r.wire_x, "nozzle_x": round(nozzle_x, 2),
                     "defect": r.defect})
    lab = pd.DataFrame(rows)
    lab.to_csv(out / "labels.csv", index=False)
    return lab


def check_ncnn_vs_torch(m: str, lab: pd.DataFrame) -> dict:
    import cv2
    from ultralytics import YOLO
    sys.path.insert(0, str(PI))
    from ncnn_detector import Detector
    det = Detector(PI / "models" / f"{m}_wire", threads=4)
    torch_model = YOLO(str(RES / "weights" / f"{m}_wire.pt"))
    d_wire, d_noz, both = [], [], 0
    for r in lab.itertuples():
        img = cv2.imread(str(PI / "bench_frames" / r.image))
        a = det(img)
        b = torch_model.predict(img, imgsz=320, conf=0.25, device="cpu", verbose=False)[0].boxes
        tb = {}
        for c, name in ((0, "wire"), (1, "nozzle")):
            sel = (b.cls == c).nonzero().flatten()
            if len(sel):
                j = sel[b.conf[sel].argmax()]
                tb[name] = float((b.xyxy[j][0] + b.xyxy[j][2]) / 2)
        if a["wire"] is not None and "wire" in tb:
            d_wire.append(abs(a["wire"].x - tb["wire"]))
            both += 1
        if a["nozzle"] is not None and "nozzle" in tb:
            d_noz.append(abs(a["nozzle"].x - tb["nozzle"]))
    return {"model": m, "frames": len(lab), "wire_both_found": both,
            "wire_dx_max_px": round(max(d_wire), 3) if d_wire else np.nan,
            "nozzle_dx_max_px": round(max(d_noz), 3) if d_noz else np.nan}


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pi_csv = RES / "bench_pi.csv"
    if not pi_csv.exists():
        raise SystemExit(f"{pi_csv} not found: run edge/pi/pi_bench.py on the Pi and copy the file here")
    pi = pd.read_csv(pi_csv)
    sel = pd.read_csv(RES / "model_selection.csv").set_index("model")
    pi["model_name"] = pi.model.str.replace("_wire", "", regex=False)
    pi["est_fps_3threads"] = pi.model_name.map(sel["fps_pi4_320"])
    pi["est_ram_MB"] = pi.model_name.map(sel["ram_pi4_MB_320"])
    mac = pd.read_csv(RES / "bench_mac.csv") if (RES / "bench_mac.csv").exists() else None

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m, g in pi.groupby("model_name"):
        ax.plot(g.threads, g.fps, "o-", label=f"{m}, measured on the Pi")
        ax.plot([3], [g.est_fps_3threads.iloc[0]], "x", ms=9, mew=2, color=ax.lines[-1].get_color(),
                label=f"{m}, estimate of step 1 (3 threads)")
    ax.axhline(10, color="#b33", ls="--", lw=1)
    ax.axhline(25, color="#3a3", ls="--", lw=1)
    ax.text(4.05, 10, "min 10 fps", color="#b33", va="center", fontsize=8)
    ax.text(4.05, 25, "goal 25 fps", color="#3a3", va="center", fontsize=8)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("NCNN threads")
    ax.set_ylabel("FPS (letterbox + inference + decode)")
    ax.set_ylim(0, max(30, pi.fps.max() * 1.2))
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "bench_pi.png", dpi=200)
    plt.close(fig)

    cols = ["model", "threads", "median_ms", "p95_ms", "fps", "est_fps_3threads", "rss_MB", "est_ram_MB",
            "wire_found_%", "wire_err_median_px", "temp_end_C", "throttled"]
    t = pi[cols].astype(str)
    table = "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                      + ["| " + " | ".join(r) + " |" for r in t.values])
    three = pi[pi.threads == 3].set_index("model_name")
    lines = [f"* **{m}**, 3 threads: {r.fps} fps measured vs {r.est_fps_3threads} estimated "
             f"({100 * (r.fps / r.est_fps_3threads - 1):+.0f} %), RSS {r.rss_MB:.0f} MB vs {r.est_ram_MB:.0f} MB estimated."
             for m, r in three.iterrows()]
    (RES / "bench_summary.md").write_text(
        f"# Step 5. Speed and memory on the Raspberry Pi\n\nBoard: {pi.board.iloc[0]}. "
        f"Generated by `edge/05_export_bench.py --report` from `bench_pi.csv` (`edge/pi/pi_bench.py`).\n\n"
        f"{table}\n\n" + "\n".join(lines) + "\n\n![bench](bench_pi.png)\n"
        + (f"\nReference, training machine (bench_mac.csv): " + ", ".join(
            f"{r.model} {r.threads} thr {r.fps} fps" for r in mac[mac.threads == 3].itertuples()) + "\n" if mac is not None else ""))
    print((RES / "bench_summary.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return
    for m in MODELS:
        print("exported", export(m))
    lab = bench_frames()
    chk = pd.DataFrame([check_ncnn_vs_torch(m, lab) for m in MODELS])
    chk.to_csv(RES / "ncnn_vs_torch.csv", index=False)
    print(chk.to_string(index=False))
    subprocess.run([sys.executable, str(PI / "pi_bench.py"), "--out", str(RES / "bench_mac.csv")], check=True,
                   cwd=PI)


if __name__ == "__main__":
    main()
