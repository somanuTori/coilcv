#!/usr/bin/env python
"""coilcv - computer vision assessment of a coil winding machine camera setup.

Commands
  assess    analyse your videos + setup table -> report.md with what to change in the setup
  roi       mark the wire band and the nozzle on one frame (writes band_y/band_x/nozzle_band_y)
  simulate  render a synthetic winding video with known ground truth (and optional defects)
  evaluate  run the synthetic validation grid (tracker and thesis gap method)
  params    thesis system parameters, eq. (48)-(67)
  demo      run `assess` on the bundled demo data

Examples
  python coilcv.py demo
  python coilcv.py roi --video my_videos/run1.mp4 --setup my_setup.csv
  python coilcv.py assess --videos my_videos --setup my_setup.csv --out results/my_run
  python coilcv.py simulate --out data/synthetic/stall --k 0.05 --stall 6 1.2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def cmd_assess(a):
    from src.analysis.assess import assess
    assess(a.setup, a.videos, a.out, a.only)


def cmd_demo(a):
    from src.analysis.assess import assess
    demo = ROOT / "examples" / "demo"
    assess(demo / "setup.csv", demo / "videos", a.out)


def cmd_roi(a):
    import cv2
    from src.analysis.assess import SETUP_COLUMNS
    from src.utils.video_io import open_video
    cap = open_video(str(a.video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * a.at))
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {a.video}")
    scale = min(1.0, 1000 / frame.shape[0])
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    print("1) Draw a box around the FREE WIRE SPAN: from just below the coil body to just above the nozzle tip,\n"
          "   wide enough to include both flanges. Press ENTER.")
    x, y, w, h = cv2.selectROI("wire band", small, showCrosshair=True)
    print("2) Draw a box across the NOZZLE (wire guide) body. Press ENTER (or ESC to skip).")
    nx, ny, nw, nh = cv2.selectROI("nozzle", small, showCrosshair=True)
    cv2.destroyAllWindows()
    s = 1 / scale
    vals = {"band_y": f"{int(y * s)} {int((y + h) * s)}", "band_x": f"{int(x * s)} {int((x + w) * s)}",
            "nozzle_band_y": f"{int(ny * s)} {int((ny + nh) * s)}" if nh > 0 else ""}
    print(vals)
    if a.setup:
        df = pd.read_csv(a.setup, dtype=str, keep_default_na=False) if a.setup.exists() else \
            pd.DataFrame(columns=SETUP_COLUMNS)
        m = df.video_file == a.video.name
        if not m.any():
            df = pd.concat([df, pd.DataFrame([{"video_file": a.video.name, "video_id": a.video.stem}])],
                           ignore_index=True)
            m = df.video_file == a.video.name
        for c, v in vals.items():
            df.loc[m, c] = v
        df.to_csv(a.setup, index=False)
        print(f"written to {a.setup}")


def cmd_simulate(a):
    from src.synthetic.winding_sim import SimConfig, write_outputs
    cfg = SimConfig(d_wire_mm=a.d_wire, turns_per_layer=a.turns, layers=a.layers, rpm=a.rpm, k_mm_per_px=a.k,
                    fps=a.fps, blur_px=a.blur, noise=a.noise, glare=a.glare, stalls=a.stall, gaps=a.gap)
    write_outputs(cfg, a.out)
    print(f"synthetic video + ground truth + setup.csv in {a.out}")


def cmd_evaluate(a):
    sys.argv = ["evaluate"] + (["--quick"] if a.quick else []) + ["--out", str(a.out)]
    from src.synthetic import evaluate
    evaluate.main()


def cmd_params(a):
    sys.argv = ["system_params"]
    from src.utils import system_params
    system_params.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("assess", help="analyse videos + setup table")
    p.add_argument("--videos", type=Path, required=True, help="folder with the video files")
    p.add_argument("--setup", type=Path, required=True, help="setup table (see templates/setup_template.csv)")
    p.add_argument("--out", type=Path, default=Path("results/assessment"))
    p.add_argument("--only", nargs="*", help="video_ids to process")
    p.set_defaults(fn=cmd_assess)

    p = sp.add_parser("demo", help="assess the bundled demo data")
    p.add_argument("--out", type=Path, default=Path("results/demo"))
    p.set_defaults(fn=cmd_demo)

    p = sp.add_parser("roi", help="mark wire band and nozzle on a frame")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--setup", type=Path, default=None, help="setup table to update")
    p.add_argument("--at", type=float, default=0.6, help="position in the video, 0..1")
    p.set_defaults(fn=cmd_roi)

    p = sp.add_parser("simulate", help="synthetic video with ground truth")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k", type=float, default=0.05)
    p.add_argument("--fps", type=float, default=60)
    p.add_argument("--rpm", type=float, default=300)
    p.add_argument("--turns", type=int, default=30)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--d-wire", type=float, default=0.2)
    p.add_argument("--blur", type=float, default=0.8)
    p.add_argument("--noise", type=float, default=3.0)
    p.add_argument("--glare", type=float, default=0.6)
    p.add_argument("--stall", nargs=2, type=float, action="append", default=[], metavar=("T0", "DUR"))
    p.add_argument("--gap", nargs=2, type=float, action="append", default=[], metavar=("T0", "EXTRA_MM"))
    p.set_defaults(fn=cmd_simulate)

    p = sp.add_parser("evaluate", help="synthetic validation grid")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/synthetic"))
    p.set_defaults(fn=cmd_evaluate)

    p = sp.add_parser("params", help="thesis system parameters (48)-(67)")
    p.set_defaults(fn=cmd_params)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
