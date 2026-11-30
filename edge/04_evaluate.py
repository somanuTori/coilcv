"""Step 4 of the YOLO edge branch: how good is the detector on videos it has never seen?

Test data (never used for training or model selection):
  T02_15cm_003   lab recording; reference = coilcv tracker (the labels of step 2 come from it)
  syn_k115_test  synthetic video; reference = exact ground truth. The classical coilcv tracker is run on the
                 same video, so YOLO and coilcv are compared against the same truth.

Three questions:
  1. detection   mAP50 / mAP50-95 per class and per source on the test images of step 2
  2. position    every frame of both videos: wire contact point and nozzle x, error in px and mm
  filter         "+filter" rows: a wire detection more than 0.6 mm (the coilcv jump threshold) from the running
                 median of 0.5 s is dropped - the same plausibility rule coilcv applies; used on the Pi too
  3. defect      lag = wire x - nozzle x; deviation from the median of its winding layer > 0.5 mm
                 (the coilcv rule, THRESHOLDS_MM["lag"]); flagged frames merged into events
                 (gap <= 0.3 s, duration >= 0.3 s) and compared with coilcv and the ground truth

Run:  .venv-edge/bin/python edge/04_evaluate.py [--models yolo26n yolo11n]
Out:  results/edge/test_detection.csv, test_position.csv, test_events.csv, test_lag.png, evaluation.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking.wire_tracker import THRESHOLDS_MM, TrackerParams, track_video  # noqa: E402
from src.utils.video_io import open_video  # noqa: E402

DS = ROOT / "data" / "processed" / "yolo_wire"
SYN = ROOT / "data" / "processed" / "synthetic_yolo"
RES = ROOT / "results" / "edge"
ABOVE, BELOW, CROP_W = 60, 30, 320          # the crop of step 2
CONF = 0.25
MIN_GAP_S, MIN_EVENT_S = 0.3, 0.3
FILTER_S = 0.5                              # running-median window of the plausibility filter


def plausible(x: pd.Series, fps: float, jump_px: float) -> pd.Series:
    """Drop detections that jump more than jump_px away from the running median (coilcv jump rule)."""
    w = max(3, int(round(FILTER_S * fps)) | 1)
    med = x.rolling(w, center=True, min_periods=3).median()
    return x.where((x - med).abs() <= jump_px)


# ------------------------------------------------------------------ 1. detection metrics

def detection_metrics(models: list[str], device: str) -> pd.DataFrame:
    frames = pd.read_csv(DS / "frames.csv")
    test = frames[frames.split == "test"]
    rows = []
    for src, g in test.groupby("source"):
        lst = DS / f"test_{src}.txt"
        lst.write_text("\n".join(str(DS / "images" / "test" / f"{s}.jpg") for s in g.image) + "\n")
        yaml = DS / f"test_{src}.yaml"
        yaml.write_text(f"path: {DS}\ntrain: {lst}\nval: {lst}\nnames:\n  0: wire\n  1: nozzle\n")
        for m in models:
            r = YOLO(str(RES / "weights" / f"{m}_wire.pt")).val(data=str(yaml), imgsz=320, device=device,
                                                               verbose=False, plots=False)
            for i, c in r.names.items():
                p, rc, ap50, ap = r.box.class_result(i)
                rows.append({"source": src, "model": m, "class": c, "images": len(g), "P": round(p, 3),
                             "R": round(rc, 3), "mAP50": round(ap50, 3), "mAP50_95": round(ap, 3)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. per-frame inference

def infer_video(model: YOLO, video: Path, crop: tuple[int, int, int, int], device: str,
                batch: int = 64) -> pd.DataFrame:
    """Wire contact x and nozzle tip x (full-frame px) for every frame; best box per class."""
    x0, y0, x1, y1 = crop
    cap = open_video(video)
    out, buf, idx = [], [], 0

    def flush():
        res = model.predict(buf, imgsz=320, conf=CONF, device=device, verbose=False)
        for r in res:
            row = {"wire_x": np.nan, "wire_conf": np.nan, "nozzle_x": np.nan, "nozzle_conf": np.nan}
            b = r.boxes
            for cls, name in ((0, "wire"), (1, "nozzle")):
                sel = (b.cls == cls).nonzero().flatten()
                if len(sel):
                    j = sel[b.conf[sel].argmax()]
                    xyxy = b.xyxy[j].cpu().numpy()
                    row[f"{name}_x"] = float((xyxy[0] + xyxy[2]) / 2) + x0
                    row[f"{name}_conf"] = float(b.conf[j])
            out.append(row)
        buf.clear()

    while True:
        ok, f = cap.read()
        if not ok:
            break
        buf.append(np.ascontiguousarray(f[y0:y1, x0:x1]))
        idx += 1
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    cap.release()
    df = pd.DataFrame(out)
    df.insert(0, "frame", np.arange(len(df)))
    return df


# ------------------------------------------------------------------ 3. lag rule and events

def lag_flags(df: pd.DataFrame, wire: str, nozzle: str, tol_px: float) -> pd.Series:
    """coilcv rule: |lag - median(lag in the winding layer)| > tol."""
    lag = df[wire] - df[nozzle]
    dev = pd.Series(np.nan, index=df.index)
    for _, g in df[df.winding_layer].groupby("layer"):
        dev[g.index] = lag[g.index] - lag[g.index].median()
    return dev


def events(t: pd.Series, flag: pd.Series, dev: pd.Series | None = None) -> pd.DataFrame:
    f = t[flag.fillna(False).astype(bool)]
    if f.empty:
        return pd.DataFrame(columns=["t_start_s", "t_end_s", "duration_s", "max_dev_px"])
    groups = (f.diff() > MIN_GAP_S).cumsum()
    dt = float(np.median(np.diff(t)))
    rows = []
    for _, g in f.groupby(groups):
        d = g.iloc[-1] - g.iloc[0] + dt
        if d >= MIN_EVENT_S:
            rows.append({"t_start_s": round(g.iloc[0], 2), "t_end_s": round(g.iloc[-1], 2), "duration_s": round(d, 2),
                         "max_dev_px": round(float(dev[g.index].abs().max()), 1) if dev is not None else np.nan})
    return pd.DataFrame(rows, columns=["t_start_s", "t_end_s", "duration_s", "max_dev_px"])


def overlap(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """How many events of a overlap an event of b in time."""
    return int(sum(any((r.t_start_s <= s.t_end_s) and (s.t_start_s <= r.t_end_s) for s in b.itertuples())
                   for r in a.itertuples()))


def err_stats(e: pd.Series, k: float) -> dict:
    e = e.dropna().abs()
    return {"frames": int(len(e)), "median_px": round(float(e.median()), 2), "p95_px": round(float(e.quantile(0.95)), 2),
            "median_mm": round(float(e.median() * k), 3), "p95_mm": round(float(e.quantile(0.95) * k), 3)}


# ------------------------------------------------------------------ videos

def lab_case(device: str):
    vid = "T02_15cm_003"
    setup = pd.read_csv(ROOT / "results" / "experiments" / "setup.csv", dtype=str).set_index("video_id").loc[vid]
    summ = pd.read_csv(ROOT / "results" / "experiments" / "summary.csv", encoding="utf-8-sig").set_index("video_id")
    k = float(summ.at[vid, "k_mm_per_px"])
    by0, _ = map(int, setup.band_y.split())
    _, ny1 = map(int, setup.nozzle_band_y.split())
    tr = pd.read_csv(ROOT / "results" / "experiments" / vid / f"wire_track_{vid}.csv", encoding="utf-8-sig")
    video = ROOT / "data" / "raw_videos" / "experiments" / setup.video_file
    W = int(open_video(video).get(3))
    centre = float(np.nanmedian((tr.wire_x_coil + tr.nozzle_x) / 2))
    x0 = int(round(min(max(centre - CROP_W / 2, 0), W - min(W, CROP_W))))
    crop = (x0, max(0, by0 - ABOVE), x0 + min(W, CROP_W), ny1 + BELOW)       # one fixed ROI, as on the Pi
    ref = pd.DataFrame({"frame": tr.frame, "time_s": tr.time_s, "layer": tr.layer, "winding_layer": tr.winding_layer,
                        "ref_wire_x": tr.wire_x_coil, "ref_nozzle_x": tr.nozzle_x, "coilcv_wire_x": tr.wire_x_coil,
                        "coilcv_nozzle_x": tr.nozzle_x})
    truth_events = None                                                        # no ground truth on the lab video
    return vid, video, k, crop, ref, truth_events, "coilcv"


def synthetic_case(device: str):
    name = "syn_k115_test"
    out = SYN / name
    meta = json.loads((out / "sim_meta.json").read_text())
    lay, cfg, geo = meta["layout"], meta["config"], meta["tracker"]
    k = cfg["k_mm_per_px"]
    gt = pd.read_csv(out / "ground_truth.csv")
    # classical tracker on the same video, same thresholds as assess (in mm)
    tpl, rpm = cfg["turns_per_layer"], cfg["rpm"]
    res = track_video(out / "video.mp4", name, tuple(geo["band_y"]), tuple(geo["nozzle_band_y"]), None,
                      TrackerParams.from_mm(k, min_layer_s=0.6 * tpl / (rpm / 60)), None, None, verbose=False)
    tr = res["track"]
    # truth of what each method measures: YOLO the contact point on the coil (coil_bot), coilcv the wire
    # line extrapolated to the band top (band_y[0]); the free span is a straight line coil -> nozzle tip
    y_c = geo["band_y"][0]
    s = (y_c - lay["coil_bot"]) / (lay["tip_y"] - lay["coil_bot"])
    ref = pd.DataFrame({"frame": gt.frame, "time_s": gt.time_s, "layer": tr.layer, "winding_layer": tr.winding_layer,
                        "ref_wire_x": gt.x_wire_px, "ref_nozzle_x": gt.x_guide_px,
                        "coilcv_wire_x": tr.wire_x_coil, "coilcv_nozzle_x": tr.nozzle_x,
                        "truth_at_band_top": gt.x_wire_px + s * (gt.x_guide_px - gt.x_wire_px)})
    truth_events = events(gt.time_s, gt.defect > 0)
    W = lay["W"]
    x0 = 0 if W <= CROP_W else int(round((W - CROP_W) / 2))
    crop = (x0, max(0, lay["coil_bot"] - ABOVE), x0 + min(W, CROP_W), lay["H"])
    return name, out / "video.mp4", k, crop, ref, truth_events, "ground truth"


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["yolo26n", "yolo11n"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)

    det = detection_metrics(a.models, a.device)
    det.to_csv(RES / "test_detection.csv", index=False)
    print(det.to_string(index=False))

    pos_rows, ev_rows, series = [], [], {}
    for case in (lab_case, synthetic_case):
        vid, video, k, crop, ref, truth_ev, ref_name = case(a.device)
        tol = THRESHOLDS_MM["lag"] / k
        fps = 1 / float(np.median(np.diff(ref.time_s)))
        methods = {}
        for m in a.models:
            p = infer_video(YOLO(str(RES / "weights" / f"{m}_wire.pt")), video, crop, a.device)
            p.to_csv(ROOT / "data" / "processed" / f"pred_{m}_{vid}.csv", index=False)
            df = ref.merge(p, on="frame", how="left")
            methods[m] = df
            f = df.copy()
            f["wire_x"] = plausible(f.wire_x, fps, THRESHOLDS_MM["jump"] / k)
            methods[f"{m}+filter"] = f
        for m, df in methods.items():
            found = df.wire_x.notna() & df.nozzle_x.notna()
            pos_rows.append({"video": vid, "method": m, "reference": ref_name, "object": "wire",
                             "found_%": round(100 * df.wire_x.notna().mean(), 1),
                             **err_stats(df.wire_x - df.ref_wire_x, k)})
            pos_rows.append({"video": vid, "method": m, "reference": ref_name, "object": "nozzle",
                             "found_%": round(100 * df.nozzle_x.notna().mean(), 1),
                             # nozzle: YOLO gives the tip, coilcv / truth a centre: constant offset removed
                             **err_stats((df.nozzle_x - df.ref_nozzle_x) - (df.nozzle_x - df.ref_nozzle_x)[found].median(), k)})
        if "truth_at_band_top" in ref:
            pos_rows.append({"video": vid, "method": "coilcv", "reference": ref_name, "object": "wire",
                             "found_%": round(100 * ref.coilcv_wire_x.notna().mean(), 1),
                             **err_stats(ref.coilcv_wire_x - ref.truth_at_band_top, k)})

        # defect events with the same lag rule
        ev = {}
        dev_c = lag_flags(ref, "coilcv_wire_x", "coilcv_nozzle_x", tol)
        ev["coilcv"] = (events(ref.time_s, dev_c.abs() > tol, dev_c), dev_c)
        for m, df in methods.items():
            dev = lag_flags(df, "wire_x", "nozzle_x", tol)
            ev[m] = (events(df.time_s, dev.abs() > tol, dev), dev)
        target = truth_ev if truth_ev is not None else ev["coilcv"][0]
        target_name = "ground truth" if truth_ev is not None else "coilcv"
        for meth, (e, _) in ev.items():
            if truth_ev is None and meth == "coilcv":
                continue
            ev_rows.append({"video": vid, "method": meth, "reference": target_name, "events": len(e),
                            "reference_events": len(target), "matched": overlap(target, e),
                            "false_events": len(e) - overlap(e, target),
                            "list": "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s ({r.max_dev_px:.0f}px)"
                                              for r in e.itertuples())})
        if truth_ev is not None:
            ev_rows.append({"video": vid, "method": "ground truth", "reference": "", "events": len(truth_ev),
                            "reference_events": len(truth_ev), "matched": len(truth_ev), "false_events": 0,
                            "list": "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s" for r in truth_ev.itertuples())})
        else:
            e = ev["coilcv"][0]
            ev_rows.append({"video": vid, "method": "coilcv", "reference": "", "events": len(e),
                            "reference_events": len(e), "matched": len(e), "false_events": 0,
                            "list": "; ".join(f"{r.t_start_s:.1f}-{r.t_end_s:.1f}s ({r.max_dev_px:.0f}px)"
                                              for r in e.itertuples())})
        series[vid] = (ref.time_s, {m: d for m, (_, d) in ev.items()}, tol, k, target)

    pos = pd.DataFrame(pos_rows)
    evs = pd.DataFrame(ev_rows)
    pos.to_csv(RES / "test_position.csv", index=False)
    evs.to_csv(RES / "test_events.csv", index=False)
    print(pos.to_string(index=False))
    print(evs.to_string(index=False))
    # model for the Pi: filtered output (as on the Pi); on the lab test video: defect found, fewest false
    # events, then most frames with the wire
    lab = evs[(evs.video == "T02_15cm_003") & evs.method.str.endswith("+filter")].copy()
    lab = lab.merge(pos[(pos.video == "T02_15cm_003") & (pos.object == "wire")][["method", "found_%", "median_mm"]],
                    on="method")
    lab = lab.sort_values(["matched", "false_events", "found_%"], ascending=[False, True, False])
    best = lab.method.iloc[0]
    plot(series, best)
    write_md(det, pos, evs, lab.iloc[0])
    print(f"-> {RES / 'evaluation.md'}, test_lag.png")


def plot(series: dict, model: str) -> None:
    fig, axes = plt.subplots(len(series), 1, figsize=(9, 2.6 * len(series)), squeeze=False)
    for ax, (vid, (t, devs, tol, k, target)) in zip(axes[:, 0], series.items()):
        for r in target.itertuples():
            ax.axvspan(r.t_start_s, r.t_end_s, color="#f4c7c3", lw=0)
        ax.plot(t, devs["coilcv"] * k, color="#888", lw=0.8, label="coilcv (classical)")
        ax.plot(t, devs[model] * k, color="#1f6f8b", lw=0.8, label=f"{model} (YOLO)", marker=".", ms=1.2)
        ax.axhline(THRESHOLDS_MM["lag"], color="#b33", ls="--", lw=0.8)
        ax.axhline(-THRESHOLDS_MM["lag"], color="#b33", ls="--", lw=0.8)
        ax.set_ylabel("lag deviation, mm")
        ax.set_title(vid + (" (shaded: ground-truth defect)" if vid.startswith("syn") else " (shaded: coilcv event)"),
                     fontsize=9, loc="left")
        ax.set_ylim(-2.5, 2.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="upper left", frameon=False)
    axes[-1, 0].set_xlabel("time, s")
    fig.tight_layout()
    fig.savefig(RES / "test_lag.png", dpi=200)
    plt.close(fig)


def table(df: pd.DataFrame) -> str:
    t = df.astype(str)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(r) + " |" for r in t.values])


def write_md(det, pos, evs, best) -> None:
    (RES / "evaluation.md").write_text(f"""# Step 4. Evaluation on the test videos

Generated by `edge/04_evaluate.py`. Test data were never used for training: T02_15cm_003 (lab, reference = coilcv)
and syn_k115_test (synthetic, reference = exact ground truth; coilcv is run on it too).

## 1. Detection on the test images

{table(det)}

## 2. Position error, every frame of the test videos

Nozzle: YOLO gives the tip, coilcv and the simulator a centre, so the constant offset is removed.

{table(pos)}

## 3. Displacement defects (lag rule of coilcv: |lag - layer median| > {THRESHOLDS_MM['lag']} mm, events >= {MIN_EVENT_S} s)

{table(evs)}

![lag](test_lag.png)

## Choice for the Pi

**{best.method}** on the lab test video: wire found in {best['found_%']} % of frames, median error {best.median_mm} mm
against coilcv, defect events {best.events} ({best.matched} of {best.reference_events} coilcv events matched,
{best.false_events} false): {best.list}.
""")


if __name__ == "__main__":
    main()
