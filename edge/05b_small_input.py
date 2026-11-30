"""Step 5b of the YOLO edge branch: a smaller input to speed up the detector on the Pi.

The benchmark of step 5 on the Compute Module 4 gave 6-7 fps at 320x320, below the 10 fps minimum.
NCNN time grows ~ with the input area, so 256 / 224 / 192 should give ~1.6 / 2.0 / 2.8x. A rectangular
input does not help here: the lab ROI crops are already almost square (320 x 290-318).

For every input size, the chosen model (yolo11n, trained at 320) on the unseen lab video T02_15cm_003,
same fixed ROI and the same lag rule as step 4:
  * wire found %, median error vs coilcv (mm), defect events matched / false (with the plausibility filter)
  * NCNN export at that size -> edge/pi/models/yolo11n_wire_<size>/ (benchmarked on the Pi by pi_bench.py)
Output: results/edge/small_input.csv, small_input.md
On the Pi:  python3 edge/pi/pi_bench.py --models yolo11n_wire yolo11n_wire_256 yolo11n_wire_224 \
                --out results/edge/bench_pi_small.csv
Then --report adds the measured fps on the Pi -> small_input_pi.csv, small_input.md.

Run:  .venv-edge/bin/python edge/05b_small_input.py [--sizes 320 256 224 192] [--no-export]
      .venv-edge/bin/python edge/05b_small_input.py --report
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "edge"
PI = ROOT / "edge" / "pi"


def load(name: str):
    spec = importlib.util.spec_from_file_location("step_" + name, ROOT / "edge" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("04_evaluate")


def export(weights: Path, model: str, size: int) -> Path:
    tmp = ROOT / "data" / "processed" / "export"
    tmp.mkdir(parents=True, exist_ok=True)
    pt = tmp / f"{model}_wire_{size}.pt"
    shutil.copy(weights, pt)
    out = Path(YOLO(str(pt)).export(format="ncnn", imgsz=size, device="cpu"))
    dst = PI / "models" / f"{model}_wire_{size}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in ("model.ncnn.param", "model.ncnn.bin"):
        shutil.copy(out / f, dst / f)
    meta = (out / "metadata.yaml").read_text().splitlines()
    meta = [l if not l.startswith("description:") else
            f"description: {model} fine-tuned on the coilcv wire/nozzle dataset, NCNN input {size}" for l in meta]
    meta = [l for l in meta if not l.startswith("date:")]
    (dst / "metadata.yaml").write_text("\n".join(meta) + "\n")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--sizes", nargs="+", type=int, default=[320, 256, 224, 192])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return

    weights = RES / "weights" / f"{a.model}_wire.pt"
    vid, video, k, crop, ref, _, _ = ev.lab_case(a.device)
    tol = ev.THRESHOLDS_MM["lag"] / k
    fps = 1 / float(np.median(np.diff(ref.time_s)))
    dev_c = ev.lag_flags(ref, "coilcv_wire_x", "coilcv_nozzle_x", tol)
    ref_ev = ev.events(ref.time_s, dev_c.abs() > tol, dev_c)

    rows = []
    for s in a.sizes:
        p = infer(YOLO(str(weights)), video, crop, a.device, s)
        df = ref.merge(p, on="frame", how="left")
        df["wire_x"] = ev.plausible(df.wire_x, fps, ev.THRESHOLDS_MM["jump"] / k)
        dev = ev.lag_flags(df, "wire_x", "nozzle_x", tol)
        e = ev.events(df.time_s, dev.abs() > tol, dev)
        st = ev.err_stats(df.wire_x - df.ref_wire_x, k)
        rows.append({"model": a.model, "imgsz": s, "area_vs_320": round((s / 320) ** 2, 2),
                     "wire_found_%": round(100 * df.wire_x.notna().mean(), 1),
                     "nozzle_found_%": round(100 * df.nozzle_x.notna().mean(), 1),
                     "wire_err_median_mm": st["median_mm"], "wire_err_p95_mm": st["p95_mm"],
                     "events": len(e), "matched": ev.overlap(ref_ev, e), "false_events": len(e) - ev.overlap(e, ref_ev),
                     "list": "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s ({r.max_dev_px:.0f}px)" for r in e.itertuples())})
        print(rows[-1])
        if not a.no_export and s != 320:
            print("exported", export(weights, a.model, s))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "small_input.csv", index=False)
    (RES / "small_input.md").write_text(
        f"# Step 5b. Smaller input, {a.model} trained at 320, unseen lab video {vid}\n\n"
        f"Reference: coilcv, {len(ref_ev)} event(s): "
        + "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s ({r.max_dev_px:.0f}px)" for r in ref_ev.itertuples())
        + ". YOLO output with the plausibility filter, same lag rule as step 4.\n\n" + ev.table(out) + "\n")
    print((RES / "small_input.md").read_text())


def report() -> None:
    acc = pd.read_csv(RES / "small_input.csv")
    pi = pd.read_csv(RES / "bench_pi_small.csv")
    pi["imgsz"] = pi.model.str.extract(r"_(\d+)$")[0].fillna("320").astype(int)
    fps = pi.pivot_table(index="imgsz", columns="threads", values="fps").add_prefix("fps_pi_").add_suffix("thr")
    t = acc.merge(fps, left_on="imgsz", right_index=True, how="left")
    t = t[["imgsz", "area_vs_320", "fps_pi_3thr", "fps_pi_4thr", "wire_found_%", "nozzle_found_%",
           "wire_err_median_mm", "matched", "false_events", "list"]]
    t.to_csv(RES / "small_input_pi.csv", index=False)
    ok = t[(t.matched >= 1) & (t.false_events == 0) & (t.fps_pi_3thr >= 10)]
    pick = ok.sort_values("imgsz", ascending=False).iloc[0] if len(ok) else None
    text = (f"# Step 5b. Smaller input: accuracy on T02_15cm_003 and speed on the Pi\n\n"
            f"Board: {pi.board.iloc[0]}. Model yolo11n trained at 320; NCNN export at each size; "
            "accuracy with the plausibility filter and the lag rule of step 4 (coilcv: 1 event, 31.3-32.9 s, 16 px). "
            "192 is not exported: the nozzle is lost.\n\n" + ev.table(t.astype(object).fillna("-")) + "\n\n"
            + (f"Choice: input **{int(pick.imgsz)}**, the largest size with the defect found, no false events and "
               f">= 10 fps at 3 threads ({pick.fps_pi_3thr} fps, {pick.fps_pi_4thr} fps at 4).\n" if pick is not None
               else "No size reaches 10 fps at 3 threads with the defect found.\n"))
    (RES / "small_input.md").write_text(text)
    print(text)


def infer(model: YOLO, video: Path, crop, device: str, size: int) -> pd.DataFrame:
    """ev.infer_video with another input size."""
    orig = model.predict

    def predict(*args, **kw):
        kw["imgsz"] = size
        return orig(*args, **kw)
    model.predict = predict
    return ev.infer_video(model, video, crop, device)


if __name__ == "__main__":
    main()
