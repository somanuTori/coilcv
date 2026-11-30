"""Step 5c of the YOLO edge branch: int8 quantisation of the NCNN models for the Pi.

The Cortex-A72 of the Compute Module 4 has no fast fp16 arithmetic, so fp16 only saves memory; int8
convolutions use the NEON integer dot products and should cut the time further. Ultralytics exports
NCNN only as fp32 / fp16, so the NCNN tools are used (brew install ncnn on macOS):
  ncnnoptimize  fuse layers               model.ncnn.*       -> opt.*
  ncnn2table    calibration (KL)          opt.* + images     -> model.table
  ncnn2int8     int8 weights + scales     opt.* + table      -> edge/pi/models/<model>_<size>_int8/

Mixed precision: the last --fp32-head convolutions (the Detect head) stay in fp32; a fully int8 model
(--fp32-head 0) loses the nozzle at 224 and gives 3-8 false lag events on T02.
Calibration: 300 train images (200 lab T06 / T07, 100 synthetic), letterboxed to the model input exactly
as the detector on the Pi does it (ncnn2table then does not resize).
Check: the NCNN detector itself (fp32 vs int8, same code as on the Pi) on every frame of the unseen lab
video T02_15cm_003 with the plausibility filter and the lag rule of step 4.
Output: results/edge/int8.csv, int8.md
On the Pi:  python3 edge/pi/pi_bench.py --models yolo11n_wire_224 yolo11n_wire_256_int8 yolo11n_wire_224_int8 \
                --out results/edge/bench_pi_int8.csv
Then --report adds the measured fps on the Pi to int8.md.

Result (CM4): int8 is only ~1.2x faster than fp32 at the same input and loses accuracy; 256 int8 (11.2 fps)
is slower than 224 fp32 (12.1 fps) and 224 int8 loses the nozzle -> the Pi keeps 224 fp32.

Run:  .venv-edge/bin/python edge/05c_int8.py [--sizes 256 224] [--fp32-head 25]
      .venv-edge/bin/python edge/05c_int8.py --report
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "edge"
PI = ROOT / "edge" / "pi"
DS = ROOT / "data" / "processed" / "yolo_wire"
sys.path.insert(0, str(PI))
from ncnn_detector import Detector  # noqa: E402

N_LAB, N_SYN = 200, 100
FP32_HEAD = 25          # last convolutions (the Detect head: box + class branches) kept in fp32 by default


def load(name: str):
    spec = importlib.util.spec_from_file_location("step_" + name, ROOT / "edge" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("04_evaluate")


def tool(name: str) -> str:
    for d in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
        if (d / name).exists():
            return str(d / name)
    p = shutil.which(name)
    if not p:
        raise SystemExit(f"{name} not found: install the NCNN tools (macOS: brew install ncnn)")
    return p


def model_dir(model: str, size: int) -> Path:
    return PI / "models" / (f"{model}_wire" if size == 320 else f"{model}_wire_{size}")


def calibration(det: Detector, size: int) -> Path:
    frames = pd.read_csv(DS / "frames.csv")
    tr = frames[frames.split == "train"]
    lab = tr[tr.source.str.startswith("T")]
    syn = tr[tr.source.str.startswith("syn")]
    pick = pd.concat([lab.sample(min(N_LAB, len(lab)), random_state=0), syn.sample(min(N_SYN, len(syn)), random_state=0)])
    out = ROOT / "data" / "processed" / f"calib_{size}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    paths = []
    for r in pick.itertuples():
        img, *_ = det.letterbox(cv2.imread(str(DS / "images" / "train" / f"{r.image}.jpg")))
        p = out / f"{r.image}.png"
        cv2.imwrite(str(p), img)
        paths.append(str(p))
    lst = out / "list.txt"
    lst.write_text("\n".join(paths) + "\n")
    return lst


def keep_fp32(param: Path, table: Path, n_last: int) -> None:
    """Drop the last n_last convolutions from the calibration table: ncnn2int8 then leaves them in fp32."""
    convs = [l.split()[1] for l in param.read_text().splitlines() if l.startswith("Convolution")]
    skip = set(convs[len(convs) - n_last:]) if n_last else set()
    lines = [l for l in table.read_text().splitlines()
             if l.split()[0].removesuffix("_param_0") not in skip]
    table.write_text("\n".join(lines) + "\n")


def quantise(model: str, size: int, fp32_head: int) -> Path:
    src = model_dir(model, size)
    det = Detector(src, threads=4)
    lst = calibration(det, size)
    work = ROOT / "data" / "processed" / f"int8_{model}_{size}"
    work.mkdir(parents=True, exist_ok=True)
    opt_p, opt_b, table = work / "opt.param", work / "opt.bin", work / "model.table"
    subprocess.run([tool("ncnnoptimize"), src / "model.ncnn.param", src / "model.ncnn.bin", opt_p, opt_b, "0"],
                   check=True, capture_output=True)
    subprocess.run([tool("ncnn2table"), opt_p, opt_b, lst, table, "mean=[0,0,0]",
                    f"norm=[{1/255:.8f},{1/255:.8f},{1/255:.8f}]", f"shape=[{size},{size},3]", "pixel=RGB",
                    "thread=8", "method=kl"], check=True, capture_output=True)
    keep_fp32(opt_p, table, fp32_head)
    dst = PI / "models" / f"{model}_wire_{size}_int8"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    subprocess.run([tool("ncnn2int8"), opt_p, opt_b, dst / "model.ncnn.param", dst / "model.ncnn.bin", table],
                   check=True, capture_output=True)
    meta = (src / "metadata.yaml").read_text().splitlines()
    meta = [l if not l.startswith("description:") else
            f"description: {model} fine-tuned on the coilcv wire/nozzle dataset, NCNN input {size}, int8 "
            f"(ncnn2int8, KL calibration on {N_LAB} lab + {N_SYN} synthetic train images, "
            f"last {fp32_head} convolutions in fp32)" for l in meta]
    (dst / "metadata.yaml").write_text("\n".join(meta) + "\n")
    return dst


def infer_ncnn(det: Detector, video: Path, crop) -> pd.DataFrame:
    x0, y0, x1, y1 = crop
    cap = ev.open_video(video)
    rows = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = det(np.ascontiguousarray(f[y0:y1, x0:x1]))
        rows.append({"wire_x": r["wire"].x + x0 if r["wire"] else np.nan,
                     "nozzle_x": r["nozzle"].x + x0 if r["nozzle"] else np.nan})
    cap.release()
    df = pd.DataFrame(rows)
    df.insert(0, "frame", np.arange(len(df)))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 224])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fp32-head", type=int, default=FP32_HEAD, help="last convolutions kept in fp32 (0: all int8)")
    a = ap.parse_args()
    if a.report:
        report()
        return

    vid, video, k, crop, ref, _, _ = ev.lab_case("cpu")
    tol = ev.THRESHOLDS_MM["lag"] / k
    fps = 1 / float(np.median(np.diff(ref.time_s)))
    dev_c = ev.lag_flags(ref, "coilcv_wire_x", "coilcv_nozzle_x", tol)
    ref_ev = ev.events(ref.time_s, dev_c.abs() > tol, dev_c)

    rows = []
    for s in a.sizes:
        q = quantise(a.model, s, a.fp32_head)
        print("int8 ->", q)
        for prec, d in (("fp32", model_dir(a.model, s)), ("int8", q)):
            p = infer_ncnn(Detector(d, threads=4), video, crop)
            df = ref.merge(p, on="frame", how="left")
            df["wire_x"] = ev.plausible(df.wire_x, fps, ev.THRESHOLDS_MM["jump"] / k)
            dev = ev.lag_flags(df, "wire_x", "nozzle_x", tol)
            e = ev.events(df.time_s, dev.abs() > tol, dev)
            st = ev.err_stats(df.wire_x - df.ref_wire_x, k)
            rows.append({"model": d.name, "imgsz": s, "precision": prec if prec == "fp32" else f"int8 (head fp32: {a.fp32_head})",
                         "bin_MB": round((d / "model.ncnn.bin").stat().st_size / 2**20, 1),
                         "wire_found_%": round(100 * df.wire_x.notna().mean(), 1),
                         "nozzle_found_%": round(100 * df.nozzle_x.notna().mean(), 1),
                         "wire_err_median_mm": st["median_mm"], "wire_err_p95_mm": st["p95_mm"],
                         "events": len(e), "matched": ev.overlap(ref_ev, e),
                         "false_events": len(e) - ev.overlap(e, ref_ev),
                         "list": "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s ({r.max_dev_px:.0f}px)"
                                           for r in e.itertuples())})
            print(rows[-1])
    out = pd.DataFrame(rows)
    out.to_csv(RES / "int8.csv", index=False)
    (RES / "int8.md").write_text(
        f"# Step 5c. int8 NCNN models, accuracy on the unseen lab video {vid}\n\n"
        f"NCNN detector of the Pi (fp32 vs int8), every frame, plausibility filter, lag rule of step 4. "
        f"Reference coilcv: " + "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s ({r.max_dev_px:.0f}px)"
                                          for r in ref_ev.itertuples()) + ".\n\n" + ev.table(out) + "\n")
    print((RES / "int8.md").read_text())


def report() -> None:
    acc = pd.read_csv(RES / "int8.csv")
    pi = pd.read_csv(RES / "bench_pi_int8.csv")
    if (RES / "bench_pi_small.csv").exists():                     # fp32 sizes measured in step 5b
        small = pd.read_csv(RES / "bench_pi_small.csv")
        pi = pd.concat([pi, small[~small.model.isin(pi.model)]], ignore_index=True)
    fps = pi.pivot_table(index="model", columns="threads", values="fps").add_prefix("fps_pi_").add_suffix("thr")
    t = acc.merge(fps[["fps_pi_3thr", "fps_pi_4thr"]], left_on="model", right_index=True, how="left")
    t = t[["model", "imgsz", "precision", "bin_MB", "fps_pi_3thr", "fps_pi_4thr", "wire_found_%", "nozzle_found_%",
           "wire_err_median_mm", "matched", "false_events", "list"]]
    t.to_csv(RES / "int8_pi.csv", index=False)
    text = (f"# Step 5c. int8 NCNN models: accuracy on T02_15cm_003 and speed on the Pi\n\n"
            f"Board: {pi.board.iloc[0]}. NCNN detector of the Pi (fp32 vs int8), every frame of the unseen lab video, "
            "plausibility filter, lag rule of step 4 (coilcv: 1 event, 31.3-32.9 s, 16 px). int8: ncnn2int8 with KL "
            "calibration, the Detect head (last 25 convolutions) in fp32.\n\n" + ev.table(t.astype(object).fillna("-"))
            + "\n\nFully int8 (head too): at 320 8 false lag events, at 256 3, at 224 the nozzle is lost; "
            "at 320 int8 gave 7.6 fps vs 6.2 fp32.\n\n"
            "Conclusion: on the Cortex-A72 int8 is only ~1.2x faster than fp32 at the same input and costs accuracy "
            "(wire found 73-76 % instead of 85-89 %). The smaller input gives more: 224 fp32 is faster than 256 int8 "
            "and finds the defect with no false events. **The Pi keeps yolo11n, input 224, fp32.**\n")
    (RES / "int8.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
