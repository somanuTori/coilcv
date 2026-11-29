"""README hero animation: the real recording T02_15cm_003 around the systematic defect,
with the tracker overlay (left) and the live measurement (right).

    python scripts/make_readme_gif.py            # -> docs/media/coilcv_demo.gif and .mp4
Needs the raw video and the full track CSV (local only).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.video_io import open_video  # noqa: E402
VID = "T02_15cm_003"
VIDEO = ROOT / "data/raw_videos/experiments/T02_15cm/IMG_9531 3.mov"
TRACK = ROOT / f"results/experiments/{VID}/wire_track_{VID}.csv"
OUT = ROOT / "docs" / "media"
BAND_Y, NOZZLE_Y, K = (560, 645), (700, 760), 0.0977
T0, T1, STEP, OUT_FPS = 25.0, 34.0, 3, 20          # every 3rd frame of 60 fps, played at 20 fps = 1x speed
CROP_Y = (330, 800)
LAG_TOL_MM = 0.5
GREEN, RED, PURPLE, BLUE = "#1a9850", "#d73027", "#7b3fa0", "#2c6fbb"


def main() -> None:
    if not VIDEO.exists() or not TRACK.exists():
        sys.exit("raw video or full track not found")
    tr = pd.read_csv(TRACK)
    fps = 1 / np.median(np.diff(tr.time_s))
    lag_med = (tr.wire_x_coil - tr.nozzle_x)[tr.winding_layer].median()
    win = tr[(tr.time_s >= T0) & (tr.time_s <= T1)]
    cap = open_video(str(VIDEO))
    tmp = Path(tempfile.mkdtemp())
    idx = win.index[::STEP]
    for n, i in enumerate(idx):
        r = tr.loc[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[CROP_Y[0]:CROP_Y[1]]
        dev_mm = r.lag_dev_px * K if pd.notna(r.lag_dev_px) else 0.0
        defect = abs(dev_mm) > LAG_TOL_MM

        fig = plt.figure(figsize=(8.4, 4.4), dpi=90)
        a = fig.add_axes([0.01, 0.0, 0.40, 0.92])
        a.imshow(rgb)
        y0 = BAND_Y[0] - CROP_Y[0]
        a.add_patch(plt.Rectangle((2, y0), rgb.shape[1] - 4, BAND_Y[1] - BAND_Y[0], fill=False, ec=GREEN, lw=1.5))
        a.add_patch(plt.Rectangle((2, NOZZLE_Y[0] - CROP_Y[0]), rgb.shape[1] - 4, NOZZLE_Y[1] - NOZZLE_Y[0],
                                  fill=False, ec=RED, lw=1.5))
        xc = r.wire_x_coil
        xn_exp = r.nozzle_x + lag_med                      # where the wire should touch the coil
        a.plot([xn_exp, xn_exp], [y0 - 40, y0 + 4], color="w", lw=1.2, ls="--")
        a.plot([xc], [y0], "o", ms=7, mfc="none", mec=RED if defect else "lime", mew=2)
        a.plot([r.nozzle_x], [(NOZZLE_Y[0] + NOZZLE_Y[1]) / 2 - CROP_Y[0]], "x", ms=8, color=RED, mew=2)
        a.text(6, 22, f"t = {r.time_s:5.1f} s", color="w", fontsize=10, family="monospace",
               bbox=dict(fc="k", alpha=0.55, lw=0))
        a.text(6, rgb.shape[0] - 10, "o wire contact   x nozzle   -- expected", color="w", fontsize=7.5,
               bbox=dict(fc="k", alpha=0.55, lw=0))
        a.set_axis_off()
        a.set_title(" real recording: 4K phone, 15 cm, 2 px per wire", fontsize=8.5, loc="left")

        b = fig.add_axes([0.49, 0.57, 0.49, 0.35])
        c = fig.add_axes([0.49, 0.12, 0.49, 0.33])
        past = win.loc[:i]
        b.plot(win.time_s, win.wire_x_coil * K, color="#ddd", lw=1)
        b.plot(past.time_s, (past.nozzle_x + lag_med) * K, color=RED, lw=1.3, label="nozzle (guide)")
        b.plot(past.time_s, past.wire_x_coil * K, color=BLUE, lw=1.3, label="wire on the coil")
        b.set_xlim(T0, T1)
        b.set_ylabel("position, mm", fontsize=8)
        b.legend(fontsize=7.5, loc="upper left", frameon=False)
        b.tick_params(labelsize=7.5)
        b.set_title("measured by coilcv, frame by frame", fontsize=9, loc="left")
        c.axhspan(-LAG_TOL_MM, LAG_TOL_MM, color=GREEN, alpha=0.1)
        c.plot(win.time_s, win.lag_dev_px * K, color="#ddd", lw=1)
        c.plot(past.time_s, past.lag_dev_px * K, color=PURPLE, lw=1.3)
        c.set_xlim(T0, T1)
        c.set_ylim(-2.0, 0.8)
        c.set_xlabel("time, s", fontsize=8)
        c.set_ylabel("wire lag, mm", fontsize=8)
        c.tick_params(labelsize=7.5)
        c.text(T0 + 0.2, 0.55, "tolerance +-0.5 mm", fontsize=7, color=GREEN)
        if defect:
            c.text(T1 - 0.2, -1.75, "DISPLACEMENT DEFECT\nwire stalls, guide moves on", ha="right", fontsize=8.5,
                   color="w", weight="bold", bbox=dict(fc=RED, lw=0, boxstyle="round,pad=0.3"))
        fig.savefig(tmp / f"f{n:04d}.png")
        plt.close(fig)
    cap.release()
    OUT.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    gif, mp4 = OUT / "coilcv_demo.gif", OUT / "coilcv_demo.mp4"
    pal = tmp / "pal.png"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(OUT_FPS), "-i", str(tmp / "f%04d.png"),
                    "-vf", "scale=760:-1:flags=lanczos,palettegen=max_colors=96", str(pal)], check=True)
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(OUT_FPS), "-i", str(tmp / "f%04d.png"),
                    "-i", str(pal), "-lavfi", "scale=760:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                    str(gif)], check=True)
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(OUT_FPS), "-i", str(tmp / "f%04d.png"),
                    "-vf", "scale=1512:-2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "23", str(mp4)], check=True)
    shutil.rmtree(tmp)
    print(f"{gif} {gif.stat().st_size / 1e6:.1f} MB, {mp4} {mp4.stat().st_size / 1e6:.1f} MB, {len(idx)} frames")


if __name__ == "__main__":
    main()
