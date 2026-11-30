"""Figures for the thesis (Ukrainian labels, no titles: the caption is in LaTeX).
With --lang en the figures used in the English abstract (referat) are drawn with English labels and a
decimal point and saved as <name>_en.png.

Every figure is drawn from the program's own results, so it changes when the results change:
  results/experiments/*            lab recordings (tracks, events, layers, summary)
  results/synthetic/*.csv    synthetic sweeps (src/synthetic/evaluate.py)
  src/utils/system_params.py thesis eqs. (48)-(60) for the scale figure
  raw lab video (optional)   one real frame for the tracker figure; skipped if the video is absent

Usage:
    python scripts/make_thesis_figures.py                       # -> outputs/thesis_figures/
    python scripts/make_thesis_figures.py --copy-to ../../../thesis/figures
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogFormatterSciNotation
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking.wire_tracker import find_slot_edges, nozzle_x_from_band, subpixel_peak, track_frame  # noqa: E402
from src.utils.system_params import K_DESIGN, N_D_MIN  # noqa: E402
from src.utils.video_io import open_video  # noqa: E402

EXP = ROOT / "results" / "experiments"
SYN = ROOT / "results" / "synthetic"
VIDEO_DIRS = [ROOT / "data" / "raw_videos" / "experiments"]

VIDEOS = ["T02_15cm_003", "T06_15cm_001", "T07_15cm_001"]
SHORT = {"T02_15cm_003": "T02_003", "T06_15cm_001": "T06", "T07_15cm_001": "T07"}
# categorical slots in fixed order (one colour per video / per series, never cycled)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
DEFECT, FLANGE = "#d03b3b", "#ec835a"
LAG_TOL_MM = 0.5          # THRESHOLDS_MM["lag"] in wire_tracker.py
CM = 1 / 2.54
WIDTH = 16.5 * CM         # A4 text width with 30/15 mm margins

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 11, "legend.fontsize": 9.5,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.edgecolor": INK2, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ---------------------------------------------------------------- helpers
LANG = "uk"               # "en": English labels, decimal point, files <name>_en.png


def L(uk: str, en: str) -> str:
    return en if LANG == "en" else uk


def num(s: str) -> str:
    return s if LANG == "en" else s.replace(".", ",")



def _comma(v, _pos=None) -> str:
    s = f"{v:.6g}"
    return num(s.replace("-", "−"))


def finish(fig, out: Path, name: str) -> Path:
    """Decimal comma on every linear axis, then save."""
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear" and axis.get_major_formatter().__class__.__name__ == "ScalarFormatter":
                axis.set_major_formatter(FuncFormatter(_comma))
            elif scale == "log":
                axis.set_major_formatter(LogFormatterSciNotation())
    path = out / f"{name}{'_en' if LANG == 'en' else ''}.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    return path


def panel(ax, letter: str) -> None:
    letter = {"а": "a", "б": "b", "в": "c"}.get(letter, letter) if LANG == "en" else letter
    ax.text(-0.01, 1.03, f"{letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=11)


def summary() -> pd.DataFrame:
    return pd.read_csv(EXP / "summary.csv", encoding="utf-8-sig").set_index("video_id")


def load_track(vid: str) -> pd.DataFrame:
    """Simplified track + positions in mm from the left flange (slot width from setup.csv)."""
    s = summary().loc[vid]
    t = pd.read_csv(EXP / vid / f"track_simplified_{vid}.csv")
    slot_px, slot_mm, k = s.slot_px, s.slot_width_mm, s.k_mm_per_px
    left = float(np.nanmedian(t.wire_x_px - t.wire_pos_norm * slot_px))   # left flange, px
    t["wire_mm"] = t.wire_pos_norm * slot_mm
    t["nozzle_mm"] = (t.nozzle_x_px - left) / slot_px * slot_mm
    t["contact_mm"] = (t.nozzle_x_px + t.lag_px - left) / slot_px * slot_mm
    t["lag_dev_mm"] = t.lag_dev_px * k
    t.attrs.update(k=k, slot_mm=slot_mm, slot_px=slot_px, left=left, rpm=s.rpm_log, fps=s.fps)
    return t


def events(vid: str) -> pd.DataFrame:
    return pd.read_csv(EXP / vid / f"wire_events_{vid}.csv", encoding="utf-8-sig")


def winding_layers(t: pd.DataFrame) -> list[pd.DataFrame]:
    return [g for _, g in t[t.winding_layer].groupby("layer")]


def find_video(name: str) -> Path | None:
    for d in VIDEO_DIRS:
        for p in (d / name, *d.glob(f"*/{Path(name).name}")):
            if p.exists():
                return p
    return None


# ---------------------------------------------------------------- 1. tracker on a real frame

# ---------------------------------------------------------------- 1.1 winding schemes (cross-section)

def _coil_frame(ax, width: float, height: float) -> None:
    """Bobbin core (bottom) and two flanges, in units of the wire diameter."""
    from matplotlib.patches import Rectangle
    grey = "#c9c7c1"
    ax.add_patch(Rectangle((-0.6, -0.6), width + 1.2, 0.6, color=grey, lw=0))
    ax.add_patch(Rectangle((-0.6, 0), 0.6, height, color=grey, lw=0))
    ax.add_patch(Rectangle((width, 0), 0.6, height, color=grey, lw=0))
    ax.set_xlim(-1.0, width + 1.0); ax.set_ylim(-0.9, height + 0.2)
    ax.set_aspect("equal"); ax.axis("off")


def _wires(ax, centres) -> None:
    from matplotlib.patches import Circle
    for x, y in centres:
        ax.add_patch(Circle((x, y), 0.5, facecolor="#d9893b", edgecolor="#7a4413", lw=0.6))


def fig_winding_schemes(out: Path, n: int = 9, layers: int = 5, seed: int = 1) -> Path:
    """Cross-section of the winding window: a) wild winding, b) orderly (orthocyclic) winding.

    Units are wire diameters. b) is exact geometry: odd layers hold n turns, even layers n-1 turns
    lying in the grooves of the layer below (vertical pitch sqrt(3)/2). a) is a deterministic
    random deposition of the same number of turns (each turn drops at a random x and rests on the
    turns below it), which reproduces the voids and crossings of a wild winding.
    """
    h_step = math.sqrt(3) / 2
    ortho = []
    for j in range(layers):
        m = n if j % 2 == 0 else n - 1
        x0 = 0.5 if j % 2 == 0 else 1.0
        ortho += [(x0 + i, 0.5 + j * h_step) for i in range(m)]
    rng = np.random.default_rng(seed)
    wild: list[tuple[float, float]] = []
    x, direction = 0.5, 1
    for _ in range(len(ortho)):
        # the guide sweeps back and forth, but the turns land with random spacing
        x_new = x + direction * (1.0 + float(rng.uniform(0.0, 0.45)))
        if not 0.5 <= x_new <= n - 0.5:
            direction = -direction
            x_new = min(max(x + direction * float(rng.uniform(0.3, 1.2)), 0.5), n - 0.5)
        x = x_new
        y = 0.5
        for (xa, ya) in wild:
            dx = abs(x - xa)
            if dx < 1.0:
                y = max(y, ya + math.sqrt(1.0 - dx * dx))
        wild.append((x, y))
    height = max(max(y for _, y in wild), max(y for _, y in ortho)) + 0.8
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 4.8 * CM), gridspec_kw=dict(wspace=0.08))
    for ax, pts, letter in ((axs[0], wild, "а"), (axs[1], ortho, "б")):
        _coil_frame(ax, n, height)
        _wires(ax, pts)
        ax.text(-0.01, 1.0, f"{letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=11)
    axs[1].annotate("щока", xy=(n + 0.3, height * 0.8), xytext=(n + 0.9, height * 0.95), fontsize=9, color=INK2,
                    ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), annotation_clip=False)
    axs[1].annotate("каркас", xy=(n * 0.85, -0.3), xytext=(n + 0.9, -0.5), fontsize=9, color=INK2,
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), annotation_clip=False)
    return finish(fig, out, "th_winding_schemes")


def fig_tracker_frame(out: Path, vid: str = "T02_15cm_003", t_s: float = 15.0) -> Path | None:
    setup = pd.read_csv(EXP / "setup.csv").set_index("video_id").loc[vid]
    video = find_video(setup.video_file)
    if video is None:
        print(f"skip tracker_frame: raw video {setup.video_file} not found")
        return None
    y0, y1 = map(int, setup.band_y.split())
    n0, n1 = map(int, setup.nozzle_band_y.split())
    cap = open_video(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = int(round(t_s * fps))
    step = max(1, n // 300)
    bands, frame = [], None
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            bands.append(cv2.cvtColor(f[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32))
        if i == target:
            frame = f
    cap.release()
    background = np.median(np.stack(bands), axis=0)                 # temporal median, as in track_video
    sl, sr = find_slot_edges(background)
    band = cv2.cvtColor(frame[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    res = np.clip(band - background, 0, None)
    x_lo, x_hi = max(0, int(sl) - 4), min(band.shape[1], int(math.ceil(sr)) + 4)
    ys = np.arange(y0, y1, dtype=float)
    y_ref = (y0 + y1) / 2
    r = track_frame(res, x_lo, x_hi, ys, y_ref, 12.0)
    a = r["wire_tilt_px_per_row"]
    b = r["wire_x"] - a * y_ref
    x_c = a * y0 + b                                                  # contact point (top of band)
    x_n = nozzle_x_from_band(frame[n0:n1])
    sub = gaussian_filter1d(res[:, x_lo:x_hi], 1.0, axis=1)
    idx = sub.argmax(axis=1)
    peaks = np.array([subpixel_peak(sub[i], idx[i]) for i in range(len(sub))]) + x_lo
    k = summary().loc[vid].k_mm_per_px

    fig = plt.figure(figsize=(WIDTH, 13.5 * CM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.05, 1], hspace=0.42, wspace=0.28)
    # (а) frame crop with bands, slot edges, fitted line and lag
    ax = fig.add_subplot(gs[0, 0])
    ya, yb = y0 - 90, n1 + 40
    xa, xb = max(0, int(sl) - 60), min(frame.shape[1], int(sr) + 60)
    ax.imshow(cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2RGB), extent=(xa, xb, yb, ya))
    tag = dict(fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    for yy, hh, c, lab in ((y0, y1 - y0, C[0], L("смуга дроту", "wire band")), (n0, n1 - n0, C[3], L("смуга сопла", "nozzle band"))):
        ax.add_patch(plt.Rectangle((xa + 2, yy), xb - xa - 4, hh, fill=False, ec=c, lw=1.1))
        ax.text(xa + 6, yy + hh - 5, lab, color=INK, va="bottom", **tag)
    for x in (sl, sr):
        ax.axvline(x, color=C[2], lw=1.0, ls="--")
    yy = np.array([y0, y1])
    ax.plot(a * yy + b, yy, color=C[1], lw=1.6)
    ym = (y1 + n0) / 2                                                # level of the lambda arrow
    ax.plot([x_c, x_c], [y0, ym], color="white", lw=0.8, ls=":")
    ax.plot([x_n, x_n], [(n0 + n1) / 2, ym], color="white", lw=0.8, ls=":")
    ax.plot([x_c], [y0], "o", ms=5, mfc="white", mec=C[1], mew=1.4)
    ax.plot([x_n], [(n0 + n1) / 2], "s", ms=5, mfc="white", mec=C[3], mew=1.4)
    ax.annotate("", xy=(x_c, ym), xytext=(x_n, ym), arrowprops=dict(arrowstyle="<->", mutation_scale=6, color="white", lw=1.0,
                                                                      shrinkA=0, shrinkB=0))
    ax.text(max(x_c, x_n) + 5, ym, r"$\lambda$", color=INK, va="center", **{**tag, "fontsize": 11})
    ax.text(x_c - 6, y0 - 4, r"$x_c$", color=INK, ha="right", va="bottom", **{**tag, "fontsize": 11})
    ax.text(x_n + 8, (n0 + n1) / 2, r"$x_n$", color=INK, va="center", **{**tag, "fontsize": 11})
    ax.text(sl - 3, ya + 6, L("щока", "flange"), color=INK, ha="right", va="top", **tag)
    ax.set_xlabel(L("x, пікс", "x, px")); ax.set_ylabel(L("y, пікс", "y, px")); ax.grid(False)
    panel(ax, "а")
    # (б) background-subtracted band, row peaks, robust line
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(res, cmap="gray_r", extent=(0, res.shape[1], y1, y0), aspect="auto",
              vmax=np.percentile(res, 99.8))
    ax.plot(peaks, ys, ".", ms=3, color=C[0], label=L("центр дроту в рядку", "wire centre in a row"))
    ax.plot(a * yy + b, yy, color=C[1], lw=1.4, label=L("робастна пряма", "robust line"))
    ax.set_xlim(r["wire_x"] - 15, r["wire_x"] + 15)
    ax.set_xlabel(L("x, пікс", "x, px")); ax.set_ylabel(L("y, пікс", "y, px")); ax.grid(False)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9, edgecolor="none")
    panel(ax, "б")
    # (в) one row: intensity profile and sub-pixel peak
    ax = fig.add_subplot(gs[1, :])
    row = int(round(y_ref - y0))
    xs = np.arange(x_lo, x_hi)
    prof = sub[row]
    i = int(prof.argmax())
    xp = peaks[row]
    m = (xs > xp - 14) & (xs < xp + 14)
    ax.plot(xs[m], res[row, x_lo:x_hi][m], color=GRID, lw=0, marker="o", ms=3.5, mfc=INK2, mec="none",
            label=L("залишок після віднімання фону", "residual after background subtraction"))
    ax.plot(xs[m], prof[m], color=C[0], drawstyle="steps-mid", label=L("згладжений профіль рядка", "smoothed row profile"))
    ax.axvline(xs[i], color=INK2, lw=0.8, ls=":", label=L("найяскравіший піксель", "brightest pixel") + f" ({xs[i]})")
    ax.axvline(xp, color=C[1], lw=1.4,
               label=L("субпіксельний центр", "sub-pixel centre") + num(f" ({xp:.2f})"))
    ax.axhline(prof[i] / 2, color=C[2], lw=0.8, ls="--", label=L("половина максимуму", "half maximum"))
    ax.set_xlabel(num(L(f"x, пікс (1 пікс = {k * 1000:.0f} мкм, діаметр дроту {0.2 / k:.1f} пікс)",
                        f"x, px (1 px = {k * 1000:.0f} µm, wire diameter {0.2 / k:.1f} px)")))
    ax.set_ylabel(L("інтенсивність, рівні сірого", "intensity, grey levels"))
    ax.legend(loc="upper left", fontsize=8.5)
    panel(ax, "в")
    return finish(fig, out, "th_tracker_frame")


# ---------------------------------------------------------------- 2. scale k: N_D and G_max,min

def fig_scale(out: Path, d_wire: float = 0.2) -> Path:
    s = summary()
    k = np.linspace(0.005, 0.13, 400)
    lab_k = (s.k_mm_per_px.min(), s.k_mm_per_px.max())
    sigma_lab = float(s.sigma_c_px.mean())
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 6.3 * CM), gridspec_kw=dict(wspace=0.32))
    for ax in axs:
        ax.axvspan(*lab_k, color=C[1], alpha=0.12, lw=0)
        ax.axvline(K_DESIGN, color=INK2, lw=0.8, ls=":")
    ax = axs[0]
    ax.plot(k, d_wire / k, color=C[0])
    ax.axhline(N_D_MIN, color=INK2, lw=0.8, ls="--")
    ax.axhline(2, color=INK2, lw=0.8, ls="--")
    ax.text(0.03, N_D_MIN + 0.6, r"$N_D = 10$: метод зазорів", fontsize=9, color=INK2)
    ax.annotate(r"$N_D = 2$: трекер дроту", xy=(0.09, 2), xytext=(0.045, 6.5), fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.text(K_DESIGN + 0.002, 33, r"$k = 0{,}02$", fontsize=9, color=INK2)
    ax.text(np.mean(lab_k), 25, "запис\nлабораторії", ha="center", fontsize=9, color=INK2)
    ax.set_ylim(0, 40); ax.set_xlim(0, 0.13)
    ax.set_xlabel(r"$k$, мм/пікс"); ax.set_ylabel(r"$N_D$, пікс на діаметр дроту")
    panel(ax, "а")
    ax = axs[1]
    for sc, c, lab in ((0.5, C[0], r"$\sigma_c = 0{,}5$ пікс (проєктне)"),
                       (sigma_lab, C[1], rf"$\sigma_c = {sigma_lab:.2f}$ пікс (виміряне)".replace(".", "{,}"))):
        ax.plot(k, 3 * k * math.sqrt(2) * sc, color=c, label=lab)
    g0 = 3 * K_DESIGN * math.sqrt(2) * 0.5
    ax.axhline(g0, color=INK2, lw=0.8, ls="--")
    ax.text(0.06, g0 + 0.004, f"{g0:.3f} мм".replace(".", ","), va="bottom", fontsize=9, color=INK2)
    ax.set_xlim(0, 0.13); ax.set_ylim(0, 0.3)
    ax.set_xlabel(r"$k$, мм/пікс"); ax.set_ylabel(r"$G_{\max,\min} = 3\sigma_S$, мм")
    ax.legend(loc="upper left")
    panel(ax, "б")
    return finish(fig, out, "th_scale_vs_k")


# ---------------------------------------------------------------- 3. tracker error vs N_D (synthetic)

def fig_tracker_error(out: Path) -> Path:
    tr = pd.read_csv(SYN / "tracker_sweep.csv")
    g = tr.groupby("px_per_wire")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 6.3 * CM), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    for col, c, lab in (("pos_rmse_mm", C[0], "СКВ"), ("pos_p95_mm", C[1], "95-й процентиль")):
        mid, lo, hi = g[col].mean() * 1000, g[col].min() * 1000, g[col].max() * 1000
        ax.fill_between(mid.index, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(mid.index, mid, "o-", color=c, ms=4, label=lab)
    ax.axvspan(1.75, 2.05, color=INK2, alpha=0.08, lw=0)
    ax.text(2.15, 7.8, "лабораторні\nзаписи", fontsize=9, color=INK2, va="center")
    ax.set_xlabel(r"$N_D$, пікс на діаметр дроту"); ax.set_ylabel("похибка положення, мкм")
    ax.set_ylim(0, 14); ax.legend(loc="center right")
    panel(ax, "а")
    ax = axs[1]
    ce = g.contact_rmse_mm.mean() * 1000
    ax.plot(ce.index, ce, "o-", color=C[2], ms=4)
    ax.fill_between(ce.index, g.contact_rmse_mm.min() * 1000, g.contact_rmse_mm.max() * 1000,
                    color=C[2], alpha=0.18, lw=0)
    ax.set_xlabel(r"$N_D$, пікс на діаметр дроту"); ax.set_ylabel("СКВ точки контакту, мкм")
    ax.set_ylim(0, 20)
    panel(ax, "б")
    return finish(fig, out, "th_tracker_error")


# ---------------------------------------------------------------- 4. gap method vs N_D (synthetic)

def fig_gap_sweep(out: Path, g_max: float = 0.042) -> Path:
    pr = pd.read_csv(SYN / "profile_sweep.csv")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 6.8 * CM), gridspec_kw=dict(wspace=0.3, width_ratios=[1.25, 1]))
    ax = axs[0]
    ax.plot([0, 0.21], [0, 0.21], color=INK2, lw=0.8, ls=":", label="ідеальне вимірювання")
    for i, nd in enumerate([6, 8, 10, 14, 20]):
        d = pr[pr.px_per_wire == nd].dropna(subset=["gap_meas_mean"])
        ax.errorbar(d.gap_true_mm + (i - 2) * 0.002, d.gap_meas_mean, yerr=d.gap_meas_std.fillna(0),
                    fmt="o-", ms=3.5, lw=1.1, capsize=2, color=C[i], label=rf"$N_D = {nd}$")
    ax.axhline(g_max, color=DEFECT, lw=0.8, ls="--")
    ax.text(0.205, g_max + 0.004, r"поріг $G_{\max}$", color=DEFECT, ha="right", fontsize=9)
    ax.set_xlim(-0.01, 0.21); ax.set_ylim(-0.02, 0.22)
    ax.set_xlabel("справжній зазор, мм"); ax.set_ylabel("виміряний зазор, мм")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=3)
    panel(ax, "а")
    ax = axs[1]
    nd = pr.groupby("px_per_wire")
    fd = nd.false_defects.mean()
    ax.bar(fd.index.astype(str), fd, color=C[0], width=0.6)
    fail = pr.groupby("px_per_wire").centres.mean() < 2          # ~1 centre per profile: nothing measured
    for x, v, f in zip(fd.index.astype(str), fd, fail):
        if f:
            ax.text(x, 0.05, "витки не знайдено", ha="center", va="bottom", rotation=90, fontsize=8.5, color=INK2)
    ax.set_ylim(0, 1.75)
    ax.set_xlabel(r"$N_D$, пікс на діаметр дроту"); ax.set_ylabel("хибних дефектів на профіль")
    ax.grid(axis="x", visible=False)
    panel(ax, "б")
    return finish(fig, out, "th_gap_sweep")


# ---------------------------------------------------------------- 5. wire tracks of the 3 videos

def shade_events(ax, vid: str) -> None:
    for _, e in events(vid).iterrows():
        if e["class"] == "displacement_defect":
            ax.axvspan(e.t_start_s, e.t_end_s, color=DEFECT, alpha=0.18, lw=0)
        elif e["class"] == "flange_turnaround":
            ax.axvspan(e.t_start_s, e.t_end_s, color=FLANGE, alpha=0.25, lw=0)
        elif e["class"] == "tracking_artifact":
            ax.axvspan(e.t_start_s, e.t_end_s, fc="none", ec=INK2, hatch="////", lw=0, alpha=0.5)


def fig_tracks(out: Path) -> Path:
    fig, axs = plt.subplots(3, 1, figsize=(WIDTH, 15 * CM), gridspec_kw=dict(hspace=0.55))
    for ax, vid, letter in zip(axs, VIDEOS, "абв"):
        t = load_track(vid)
        for g in winding_layers(t):
            ax.axvspan(g.time_s.iloc[0], g.time_s.iloc[-1], color=INK2, alpha=0.06, lw=0)
        shade_events(ax, vid)
        ax.plot(t.time_s, t.nozzle_mm, color=C[3], lw=1.0, label="сопло напрямної")
        ax.plot(t.time_s, t.wire_mm, color=C[0], lw=1.1, label="дріт (точка в смузі)")
        ax.set_ylim(-0.8, max(t.attrs["slot_mm"], t.nozzle_mm.max()) + 0.5)
        ax.set_xlim(0, t.time_s.max())
        ax.set_ylabel("положення, мм")
        ax.text(1.0, 1.02, f"{SHORT[vid]}: {t.attrs['rpm']:.0f} об/хв", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.5, color=INK2)
        panel(ax, letter)
    axs[-1].set_xlabel("час, с")
    from matplotlib.patches import Patch
    h, l = axs[0].get_legend_handles_labels()
    h += [Patch(color=INK2, alpha=0.12), Patch(color=DEFECT, alpha=0.3), Patch(color=FLANGE, alpha=0.4),
          Patch(fc="none", ec=INK2, hatch="////", lw=0)]
    l += ["робочий шар", "дефект зміщення", "розворот біля щоки", "артефакт трекінгу"]
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    return finish(fig, out, "th_wire_tracks")


# ---------------------------------------------------------------- 6. lag deviation along the slot

def fig_lag_along_slot(out: Path) -> Path:
    sysd = pd.read_csv(EXP / "defects_across_videos.csv", encoding="utf-8-sig")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 7 * CM), sharey=True, gridspec_kw=dict(wspace=0.08))
    slot_mm = None
    for i, vid in enumerate(VIDEOS):
        t = load_track(vid)
        slot_mm = t.attrs["slot_mm"]
        ev = events(vid)
        for _, e in ev[ev["class"].isin(["flange_turnaround", "tracking_artifact"])].iterrows():
            t.loc[t.time_s.between(e.t_start_s - 0.1, e.t_end_s + 0.1), "lag_dev_mm"] = np.nan
        for ax, g in zip(axs, winding_layers(t)):
            g = g.sort_values("time_s")
            ax.plot(g.wire_mm, g.lag_dev_mm, color=C[i], lw=0.9, label=SHORT[vid])
    for j, ax in enumerate(axs):
        ax.axhspan(-LAG_TOL_MM, LAG_TOL_MM, color=INK2, alpha=0.07, lw=0)
        for _, r in sysd[sysd.winding_layer_no == j + 1].iterrows():
            ax.axvline(r.pos_norm_mean * slot_mm, color=DEFECT, lw=0.9, ls="--")
            txt = L("систематичний\n(3 записи)", "recurring\n(3 recordings)") if r.systematic else L("1 запис", "1 recording")
            ax.text(r.pos_norm_mean * slot_mm - 0.15, -2.05, txt, ha="right", va="bottom", fontsize=8.5,
                    color=DEFECT)
        ax.set_xlim(0, slot_mm)
        ax.text(0.02, 0.97, L(f"{j + 1}-й робочий шар", ("first", "second")[j] + " working layer"), transform=ax.transAxes, va="top", fontsize=9.5, color=INK2)
        panel(ax, "аб"[j])
    fig.supxlabel(L("положення дроту в пазу від лівої щоки, мм", "wire position in the slot from the left flange, mm"), fontsize=11, y=-0.04)
    axs[0].set_ylabel(L(r"$\Delta\lambda$, мм", r"$\Delta\lambda$, mm"))
    axs[0].set_ylim(-2.2, 0.8)
    axs[1].legend(loc="lower left")
    return finish(fig, out, "th_lag_along_slot")


# ---------------------------------------------------------------- 7. the defect event, zoomed

def fig_defect_event(out: Path, vid: str = "T02_15cm_003", pad_s: float = 4.0) -> Path:
    t = load_track(vid)
    e = events(vid)
    e = e[e["class"] == "displacement_defect"].iloc[0]
    w = t[(t.time_s > e.t_start_s - pad_s) & (t.time_s < e.t_end_s + pad_s)]
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 10 * CM), sharex=True,
                            gridspec_kw=dict(hspace=0.25, height_ratios=[1.3, 1]))
    for ax in axs:
        ax.axvspan(e.t_start_s, e.t_end_s, color=DEFECT, alpha=0.12, lw=0)
    ax = axs[0]
    ax.plot(w.time_s, w.nozzle_mm, color=C[3], label=r"сопло напрямної $x_n$")
    ax.plot(w.time_s, w.contact_mm, color=C[0], label=r"точка контакту дроту $x_c$")
    ax.set_ylabel("положення в пазу, мм"); ax.legend(loc="upper left")
    panel(ax, "а")
    ax = axs[1]
    ax.plot(w.time_s, w.lag_dev_mm, color=C[1])
    for v in (LAG_TOL_MM, -LAG_TOL_MM):
        ax.axhline(v, color=DEFECT, lw=0.8, ls="--")
    ax.text(w.time_s.iloc[-1], -LAG_TOL_MM - 0.08, "поріг ±0,5 мм", color=DEFECT, fontsize=9, ha="right", va="top")
    ax.set_ylabel(r"$\Delta\lambda$, мм"); ax.set_xlabel("час, с")
    panel(ax, "б")
    return finish(fig, out, "th_defect_event")


# ---------------------------------------------------------------- 8. wobble spectrum -> spindle speed

def fig_spectrum(out: Path) -> Path:
    """Wobble spectrum of each winding layer, computed exactly as in process_check.spindle_frequency."""
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 6.3 * CM), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, vid, letter in zip(axs, VIDEOS, "абв"):
        t = load_track(vid).rename(columns={"wire_x_px": "wire_x"})
        fps, rpm = t.attrs["fps"], t.attrs["rpm"]
        pc = pd.read_csv(EXP / vid / f"process_check_{vid}.csv", encoding="utf-8-sig").set_index("quantity")
        rpm_video = pc.loc["spindle speed, rpm", "video"]
        ax.axvspan(0.6 * rpm, 1.4 * rpm, color=C[0], alpha=0.07, lw=0)
        ax.axvline(rpm, color=INK2, lw=0.8, ls="--")
        for j, g in enumerate(winding_layers(t)):
            x = g[~g.anomaly].wire_x.interpolate().dropna().to_numpy()
            if len(x) < 4 * fps:
                continue
            f, P = welch(detrend(x), fs=fps, nperseg=min(len(x), int(8 * fps)))
            r = f * 60
            ax.semilogy(r, P, color=C[j], lw=1.0, label=f"{j + 1}-й шар")
            m = (r >= 0.6 * rpm) & (r <= 1.4 * rpm)
            ax.plot([r[m][P[m].argmax()]], [P[m].max()], "o", ms=5, mfc="white", mec=C[j], mew=1.4)
        ax.set_xlim(0, 2.2 * rpm)
        ax.set_xlabel("частота, об/хв")
        ax.text(0.97, 0.97, f"{SHORT[vid]}\nпрограма {rpm:.0f}\nвідео {rpm_video:.0f}".replace(".", ","),
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
        panel(ax, letter)
    axs[0].set_ylim(1e-6, 3)
    axs[0].set_ylabel(r"спектральна густина, пікс$^2$/Гц")
    axs[0].legend(loc="lower left", fontsize=8.5)
    return finish(fig, out, "th_spectrum")


FIGURES = [fig_winding_schemes, fig_tracker_frame, fig_scale, fig_tracker_error, fig_gap_sweep, fig_tracks,
           fig_lag_along_slot, fig_defect_event, fig_spectrum]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "thesis_figures")
    ap.add_argument("--copy-to", type=Path, help="also copy the PNGs here (e.g. the thesis figures/ folder)")
    ap.add_argument("--only", nargs="*", help="function names to run, e.g. fig_scale")
    ap.add_argument("--lang", choices=["uk", "en"], default="uk", help="en: English labels, files <name>_en.png")
    a = ap.parse_args()
    global LANG
    LANG = a.lang
    a.out.mkdir(parents=True, exist_ok=True)
    made = [f(a.out) for f in FIGURES if not a.only or f.__name__ in a.only]
    if a.copy_to:
        a.copy_to.mkdir(parents=True, exist_ok=True)
        for p in filter(None, made):
            shutil.copy2(p, a.copy_to / p.name)
        print("copied to", a.copy_to)


if __name__ == "__main__":
    main()
