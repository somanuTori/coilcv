"""Step 7 of the YOLO edge branch: thesis figures of the YOLO section (Ukrainian labels, no titles; the
caption is in LaTeX). Same style as scripts/make_thesis_figures.py.

  th_yolo_pi_fps.png      speed of the detector on the Compute Module 4 vs NCNN threads, input 320 / 256 / 224
                          (bench_pi_small.csv), the 10 fps minimum and the step-1 estimate
  th_yolo_pi_runtime.png  the runtime on the module (T02 replayed in real time): lag deviation of the Pi vs the
                          offline coilcv track, DEFECT frames, and the speed factor sent to the motors

With --lang en both figures get English labels and an _en suffix (referat, README, project site:
--copy-to docs/figures/edge).

Run:  .venv-edge/bin/python edge/07_thesis_figures.py [--lang en] [--copy-to ../../../thesis/figures]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "edge"
OUT = ROOT / "outputs" / "thesis_figures"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, DEFECT = "#0b0b0b", "#52514e", "#d9d8d4", "#d03b3b"
CM = 1 / 2.54
WIDTH = 16.5 * CM
LAG_TOL_MM = 0.5
LANG = "uk"


def L(uk: str, en: str) -> str:
    return en if LANG == "en" else uk

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 11, "legend.fontsize": 9.5,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.edgecolor": INK2, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False,
})


def panel(ax, letter: str) -> None:
    letter = {"а": "a)", "б": "b)"}.get(letter, letter) if LANG == "en" else letter
    ax.text(-0.09, 1.02, letter, transform=ax.transAxes, fontsize=12, va="bottom", ha="left")


def comma(ax) -> None:
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: (f"{v:g}" if LANG == "en" else f"{v:g}".replace(".", ",")).replace("-", "\u2212"))
    ax.yaxis.set_major_formatter(f)


def finish(fig, out: Path, name: str) -> Path:
    p = out / f"{name}{'_en' if LANG == 'en' else ''}.png"
    fig.savefig(p)
    plt.close(fig)
    print("->", p)
    return p


def fig_fps(out: Path) -> Path:
    pi = pd.read_csv(RES / "bench_pi_small.csv")
    pi["imgsz"] = pi.model.str.extract(r"_(\d+)$")[0].fillna("320").astype(int)
    est = pd.read_csv(RES / "model_selection.csv").set_index("model").at["yolo11n", "fps_pi4_320"]
    fig, ax = plt.subplots(figsize=(WIDTH, 6.5 * CM))
    for c, (s, g) in zip(C, sorted(pi.groupby("imgsz"), key=lambda x: -x[0])):
        ax.plot(g.threads, g.fps, "o-", color=c, label=L(f"вхід {s}$\\times${s}", f"input {s}$\\times${s}"))
    ax.plot([3], [est], "x", ms=9, mew=2, color=C[0], label=L("оцінка кроку вибору (320, 3 потоки)", "selection-step estimate (320, 3 threads)"))
    ax.axhline(10, color=DEFECT, lw=0.8, ls="--")
    ax.text(4.1, 10, L("мінімум\n10 кадр/с", "minimum\n10 fps"), color=DEFECT, fontsize=9, va="center")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.8, 4.6)
    ax.set_ylim(0, 20)
    comma(ax)
    ax.set_xlabel(L("кількість потоків NCNN", "NCNN threads"))
    ax.set_ylabel(L("кадр/с", "fps"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    return finish(fig, out, "th_yolo_pi_fps")


def fig_runtime(out: Path, run: str = "demo_realtime") -> Path:
    fr = pd.read_csv(RES / "runtime" / run / "frames.csv")
    s = json.loads((RES / "runtime" / run / "summary.json").read_text())
    k = s["k_mm_per_px"]
    vid = "T02_15cm_003"
    tr = pd.read_csv(ROOT / "results" / "experiments" / vid / f"wire_track_{vid}.csv", encoding="utf-8-sig")
    ref = pd.read_csv(RES / "test_events.csv")
    e = ref[(ref.video == vid) & (ref.method == "coilcv")].list.iloc[0]            # "31.3-32.9s (16px)"
    t0, t1 = map(float, e.split("s")[0].split("-"))
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 9.5 * CM), sharex=True,
                            gridspec_kw=dict(hspace=0.25, height_ratios=[1.6, 1]))
    for ax in axs:
        ax.axvspan(t0, t1, color=DEFECT, alpha=0.12, lw=0)
    ax = axs[0]
    win = tr.winding_layer.astype(bool)
    ax.plot(tr.time_s.where(win), (tr.lag_dev_px * k).where(win), color=INK2, lw=0.9, alpha=0.7,
            label=L("coilcv, увесь кадр (офлайн)", "coilcv, full frame (offline)"))
    ok = fr.status.isin(["OK", "WARMUP"])
    bad = fr.status == "DEFECT"
    ax.plot(fr.time_s[ok], fr.dev_mm[ok], ".", ms=3, color=C[0], label=L("YOLO на Raspberry Pi, норма", "YOLO on Raspberry Pi, normal"))
    ax.plot(fr.time_s[bad], fr.dev_mm[bad], ".", ms=4.5, color=DEFECT, label=L("YOLO на Raspberry Pi, DEFECT", "YOLO on Raspberry Pi, DEFECT"))
    for v in (LAG_TOL_MM, -LAG_TOL_MM):
        ax.axhline(v, color=DEFECT, lw=0.8, ls="--")
    ax.set_ylim(-2, 1.2)
    ax.set_ylabel(L(r"$\Delta\lambda$, мм", r"$\Delta\lambda$, mm"))
    comma(ax)
    ax.legend(loc="lower left", fontsize=8.5)
    panel(ax, "а")
    ax = axs[1]
    ax.step(fr.time_s, fr.speed_factor, where="post", color=INK)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(L("коефіцієнт\nшвидкості", "speed\nfactor"))
    ax.set_xlabel(L("час, с", "time, s"))
    comma(ax)
    panel(ax, "б")
    return finish(fig, out, "th_yolo_pi_runtime")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy-to", type=Path)
    ap.add_argument("--lang", choices=["uk", "en"], default="uk")
    a = ap.parse_args()
    global LANG
    LANG = a.lang
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (fig_fps(OUT), fig_runtime(OUT)):
        if a.copy_to:
            shutil.copy(p, a.copy_to / p.name)


if __name__ == "__main__":
    main()
