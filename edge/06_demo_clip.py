"""Step 6 of the YOLO edge branch: demo clip for the Pi runtime and the check of its result.

Without a camera on the module, the runtime (edge/pi/pi_runtime.py) replays a recording in real time, as a
camera would deliver it. This script writes that recording: the fixed ROI of the unseen lab video
T02_15cm_003 (the same crop as in step 4), in the coilcv orientation, as a plain MP4, plus demo.json with
the scale k (mm per px) and the coilcv reference events.

  .venv-edge/bin/python edge/06_demo_clip.py                 # -> data/processed/demo/T02_roi.mp4, demo.json
  (on the Pi)  python3 edge/pi/pi_runtime.py --video demo/T02_roi.mp4 --config demo/demo.json
  .venv-edge/bin/python edge/06_demo_clip.py --check results/edge/runtime/<run>   # runtime vs coilcv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "demo"


def load(name: str):
    spec = importlib.util.spec_from_file_location("step_" + name, ROOT / "edge" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make() -> None:
    ev = load("04_evaluate")
    vid, video, k, crop, ref, _, _ = ev.lab_case("cpu")
    x0, y0, x1, y1 = crop
    cap = ev.open_video(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    OUT.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(OUT / "T02_roi.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (x1 - x0, y1 - y0))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        w.write(np.ascontiguousarray(f[y0:y1, x0:x1]))
        n += 1
    w.release()
    tol = ev.THRESHOLDS_MM["lag"] / k
    dev = ev.lag_flags(ref, "coilcv_wire_x", "coilcv_nozzle_x", tol)
    e = ev.events(ref.time_s, dev.abs() > tol, dev)
    meta = {"source": vid, "crop_in_source": [x0, y0, x1, y1], "fps": round(fps, 3), "frames": n,
            "k_mm_per_px": k, "roi": None,
            "coilcv_events": [{"t_start_s": r.t_start_s, "t_end_s": r.t_end_s, "max_dev_mm": round(r.max_dev_px * k, 3)}
                              for r in e.itertuples()]}
    (OUT / "demo.json").write_text(json.dumps(meta, indent=1))
    print(f"{n} frames {x1 - x0}x{y1 - y0} @ {fps:.1f} fps -> {OUT / 'T02_roi.mp4'}\n{json.dumps(meta, indent=1)}")


def check(run: Path) -> None:
    meta = json.loads((OUT / "demo.json").read_text())
    s = json.loads((run / "summary.json").read_text())
    fr = pd.read_csv(run / "frames.csv")
    ref = meta["coilcv_events"]
    got = s["events"]
    hit = [any(g["t_start_s"] <= r["t_end_s"] and r["t_start_s"] <= g["t_end_s"] for g in got) for r in ref]
    false = [g for g in got if not any(g["t_start_s"] <= r["t_end_s"] and r["t_start_s"] <= g["t_end_s"] for r in ref)]
    first_defect = fr[fr.status == "DEFECT"].time_s.min()
    print(f"{s['frames_processed']} frames, {s['processed_fps']} fps processed, wire used in "
          f"{100 * fr.wire_ok.mean():.1f} % of them, status: {fr.status.value_counts().to_dict()}")
    for r, h in zip(ref, hit):
        delay = first_defect - r["t_start_s"] if h else float("nan")
        print(f"coilcv {r['t_start_s']}-{r['t_end_s']} s: {'found' if h else 'MISSED'}"
              + (f", DEFECT raised {delay:+.2f} s after the coilcv start" if h else ""))
    print(f"false defects: {len(false)} {false}")
    print(f"speed factor: min {fr.speed_factor.min():.2f}, frames below 1.0: {(fr.speed_factor < 1).mean() * 100:.1f} %")
    plot(run, fr, ref, s)


def plot(run: Path, fr: pd.DataFrame, ref: list, s: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for r in ref:
        for a in (ax, ax2):
            a.axvspan(r["t_start_s"], r["t_end_s"], color="#f4c7c3", lw=0)
    turn = fr.status.isin(["TURN", "IDLE"])
    ax.scatter(fr.time_s[turn], [0] * int(turn.sum()), s=2, color="#bbb", label="IDLE / TURN (no check)")
    ok = fr.status != "DEFECT"
    ax.plot(fr.time_s[ok], fr.dev_mm[ok], ".", ms=2.5, color="#1f6f8b", label="lag deviation, OK")
    ax.plot(fr.time_s[~ok], fr.dev_mm[~ok], ".", ms=4, color="#c0392b", label="lag deviation, DEFECT")
    for y in (0.5, -0.5):
        ax.axhline(y, color="#b33", ls="--", lw=0.8)
    ax.set_ylabel("lag deviation, mm")
    ax.set_ylim(-2, 2)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=3)
    ax.set_title(f"Pi runtime, {s['model']} input {s['imgsz']}, {s['processed_fps']} fps processed "
                 "(shaded: coilcv event)", fontsize=9, loc="left")
    ax2.step(fr.time_s, fr.speed_factor, where="post", color="#333", lw=1)
    ax2.set_ylabel("speed factor")
    ax2.set_ylim(0, 1.1)
    ax2.set_xlabel("time, s")
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(run.parent / f"{run.name}.png", dpi=200)
    plt.close(fig)
    print(f"-> {run.parent / (run.name + '.png')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, help="runtime log folder to compare with the coilcv events")
    a = ap.parse_args()
    check(a.check) if a.check else make()


if __name__ == "__main__":
    main()
