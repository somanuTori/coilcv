"""Track the wire position inside the coil slot, frame by frame.

Method (see config/processing_config.yaml: intensity_projection_subpixel_gaussian):
1. Take a horizontal band of the frame between the coil body and the nozzle tip,
   where the wire is a thin bright line on a dark background.
2. Remove everything static (flanges, rims, background) by subtracting the
   temporal median of the band. Only the moving wire remains.
3. In every row of the band find the brightest residual pixel inside the slot and
   refine it to sub-pixel precision with a Gaussian (log-parabola) fit.
4. Fit a straight line x(y) through the row peaks (robust to outliers) and report
   the wire x at the band centre, plus the wire tilt.
5. Normalise x by the slot edges (0 = left flange, 1 = right flange), split the
   trajectory into layers at direction reversals and flag frames that deviate
   from a smooth traverse.

Usage:
    python src/tracking/wire_tracker.py \
        --video "data/raw_videos/experiments/T02_15cm/IMG_9531 3.mov" \
        --video-id T02_15cm_003 \
        --band-y 560 645 --nozzle-band-y 700 760
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter

from src.utils.video_io import open_video


# ---------------------------------------------------------------- reading

def nozzle_x_from_band(band_bgr: np.ndarray, min_pixels: int = 50) -> float:
    """x of the brass nozzle (wire guide): column centroid of yellow, saturated pixels."""
    hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (h > 15) & (h < 40) & (s > 90) & (v > 90)
    cols = mask.sum(axis=0).astype(float)
    if cols.sum() < min_pixels:
        return np.nan
    return float((cols * np.arange(len(cols))).sum() / cols.sum())


def read_band(video: Path, y0: int, y1: int,
              nozzle_band: tuple[int, int] | None = None,
              band_x: tuple[int, int] | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """band_x crops the frame horizontally first; all x values are then relative to band_x[0]."""
    cap = open_video(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    bands, nozzle = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if band_x:
            frame = frame[:, band_x[0]:band_x[1]]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bands.append(gray[y0:y1])
        nozzle.append(nozzle_x_from_band(frame[nozzle_band[0]:nozzle_band[1]]) if nozzle_band else np.nan)
    cap.release()
    if not bands:
        raise RuntimeError(f"No frames read from {video}")
    return np.stack(bands).astype(np.float32), fps, np.array(nozzle)


# ---------------------------------------------------------------- slot edges

def find_slot_edges(background: np.ndarray, min_width: int = 30) -> tuple[float, float]:
    """Slot = the widest dark run in the column profile of the static background."""
    prof = gaussian_filter1d(background.mean(axis=0), 1.5)
    lo, hi = np.percentile(prof, 10), np.percentile(prof, 90)
    thr = (lo + hi) / 2
    dark = prof < thr
    best, start = (0, 0), None
    for x, d in enumerate(np.append(dark, False)):
        if d and start is None:
            start = x
        elif not d and start is not None:
            if x - start > best[1] - best[0]:
                best = (start, x)
            start = None
    left, right = best
    if right - left < min_width:
        raise RuntimeError("Slot not found: no dark run wide enough in the band.")

    def crossing(i0: int, i1: int) -> float:  # sub-pixel threshold crossing between i0 and i1
        a, b = prof[i0], prof[i1]
        return i0 + (thr - a) / (b - a) * (i1 - i0) if b != a else float(i0)

    return crossing(left - 1, left), crossing(right - 1, right)


# ---------------------------------------------------------------- per-frame wire

def subpixel_peak(row: np.ndarray, i: int) -> float:
    """Sub-pixel wire centre in one row.

    Thin wire (peak <= 3 px wide): Gaussian (log-parabola) fit through the 3 pixels around the max.
    Wide wire (flat top, e.g. 10 px at k = 0.02 mm/px): the 3-point fit is unstable on a plateau,
    so the centroid of the half-maximum region (weights = value - half max) is used instead.
    Validated on synthetic videos (src/synthetic/evaluate.py).
    """
    if i <= 0 or i >= len(row) - 1:
        return float(i)
    peak = row[i]
    half = 0.5 * peak
    lo = i
    while lo > 0 and row[lo - 1] >= half:
        lo -= 1
    hi = i
    while hi < len(row) - 1 and row[hi + 1] >= half:
        hi += 1
    if hi - lo + 1 > 3:
        w = row[lo:hi + 1] - half
        return float((w * np.arange(lo, hi + 1)).sum() / w.sum())
    a, b, c = np.log(np.maximum(row[i - 1 : i + 2], 1e-3))
    den = a - 2 * b + c
    return i + (0.5 * (a - c) / den if den < 0 else 0.0)


def track_frame(res: np.ndarray, x_lo: int, x_hi: int, ys: np.ndarray, y_ref: float,
                min_strength: float) -> dict:
    """res: background-subtracted band (rows x cols), already clipped at 0."""
    sub = gaussian_filter1d(res[:, x_lo:x_hi], 1.0, axis=1)
    idx = sub.argmax(axis=1)
    peak = sub[np.arange(len(sub)), idx]
    # Background-subtracted rows are ~0 almost everywhere, so use a high percentile
    # (+1 grey level) as the noise floor; median would be ~0 and blow the ratio up.
    noise = np.percentile(sub, 90, axis=1) + 1.0
    xs = np.array([subpixel_peak(sub[r], idx[r]) for r in range(len(sub))]) + x_lo
    ok = peak > min_strength
    out = {"wire_x": np.nan, "wire_tilt_px_per_row": np.nan, "strength": float(np.median(peak)),
           "snr": float(np.median(peak / noise)), "valid_rows": int(ok.sum())}
    if ok.sum() < max(5, len(ys) // 4):
        return out
    yv, xv = ys[ok], xs[ok]
    # Robust line fit: fit, drop rows > 2 px away, refit.
    for _ in range(2):
        a, b = np.polyfit(yv, xv, 1)
        keep = np.abs(xv - (a * yv + b)) < 2.0
        if keep.sum() < 5:
            break
        yv, xv = yv[keep], xv[keep]
    a, b = np.polyfit(yv, xv, 1)
    out.update(wire_x=float(a * y_ref + b), wire_tilt_px_per_row=float(a), valid_rows=int(len(yv)))
    return out


# ---------------------------------------------------------------- analysis

def segment_layers(pos: np.ndarray, fps: float, smooth_s: float = 0.25, min_layer_s: float = 2.0) -> np.ndarray:
    """Layer index per frame, split at direction reversals of the smoothed position."""
    filled = pd.Series(pos).interpolate(limit_direction="both").to_numpy()
    sm = gaussian_filter1d(filled, max(1.0, smooth_s * fps))
    vel = np.gradient(sm)
    sign = np.sign(gaussian_filter1d(vel, max(1.0, 0.5 * fps)))
    layer = np.zeros(len(pos), dtype=int)
    cur, last_switch = 0, 0
    for i in range(1, len(pos)):
        if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1] and i - last_switch > min_layer_s * fps:
            cur += 1
            last_switch = i
        layer[i] = cur
    return layer


def flag_anomalies(df: pd.DataFrame, fps: float, jump_px: float, resid_px: float) -> pd.DataFrame:
    x = df["wire_x"].to_numpy()
    df["dx"] = np.r_[np.nan, np.diff(x)]
    # Expected position = running median over ~0.5 s; residual shows jitter / jumps.
    win = max(3, int(round(0.5 * fps)) | 1)
    expected = median_filter(pd.Series(x).interpolate(limit_direction="both").to_numpy(), size=win, mode="nearest")
    df["wire_x_smooth"] = expected
    df["residual_px"] = x - expected
    df["flag_lost"] = df["wire_x"].isna()
    df["flag_jump"] = df["dx"].abs() > jump_px
    df["flag_residual"] = df["residual_px"].abs() > resid_px
    df["anomaly"] = df[["flag_lost", "flag_jump", "flag_residual"]].any(axis=1)
    return df


def flag_traverse_irregularity(df: pd.DataFrame, fps: float, min_coverage: float, min_duration_s: float,
                               linear_px: float, speed_tol: float, window_s: float = 0.5,
                               edge_margin: float = 0.03, max_speed_ratio: float = 1.6) -> pd.DataFrame:
    """Within real winding layers the wire should move at constant speed.

    A winding layer = a segment that covers most of the slot and lasts long enough
    (this excludes the initial park, fast repositioning moves and dwell at the flanges).
    Two checks per frame:
      * deviation from the layer's straight-line fit  > linear_px
      * local speed (over window_s) differs from the layer median by > speed_tol (fraction)
    Frames very close to the flanges are skipped (turnaround is expected there).
    """
    df["winding_layer"] = False
    df["lin_resid_px"] = np.nan
    df["local_speed_px_s"] = np.nan
    df["flag_linear"] = False
    df["flag_speed"] = False
    half = max(2, int(round(window_s * fps / 2)))
    x = df["wire_x"].to_numpy()
    t = df["time_s"].to_numpy()
    # Candidate layers: cover the slot and last long enough. Winding is the SLOWEST traverse;
    # repositioning / return moves are much faster (2-3x), so drop candidates faster than
    # max_speed_ratio x the slowest candidate.
    cand = {}
    for layer, g in df.groupby("layer"):
        g = g.dropna(subset=["wire_x"])
        if len(g) < 10:
            continue
        cov = g.wire_pos_norm.max() - g.wire_pos_norm.min()
        dur = g.time_s.iloc[-1] - g.time_s.iloc[0]
        if cov >= min_coverage and dur >= min_duration_s:
            cand[layer] = cov / dur
    slowest = min(cand.values()) if cand else 0.0
    for layer, g in df.groupby("layer"):
        g = g.dropna(subset=["wire_x"])
        if layer not in cand or cand[layer] > max_speed_ratio * slowest:
            continue
        # Moving part only: drop dwell at flanges.
        inner = g[(g.wire_pos_norm > g.wire_pos_norm.min() + edge_margin) &
                  (g.wire_pos_norm < g.wire_pos_norm.max() - edge_margin)]
        if len(inner) < 10:
            continue
        idx = inner.index.to_numpy()
        df.loc[idx, "winding_layer"] = True
        speeds = []
        for i in idx:
            lo, hi = max(idx[0], i - half), min(idx[-1], i + half)
            speeds.append((x[hi] - x[lo]) / (t[hi] - t[lo]) if hi > lo else np.nan)
        speeds = np.array(speeds)
        df.loc[idx, "local_speed_px_s"] = speeds
        med = np.nanmedian(speeds)
        speed_bad = np.abs(speeds - med) > speed_tol * abs(med)
        df.loc[idx, "flag_speed"] = speed_bad
        # Reference line fitted only on frames with normal speed, so a stall does not
        # tilt the line and smear the anomaly over the whole layer.
        ref = inner[~speed_bad] if (~speed_bad).sum() >= 10 else inner
        p = np.polyfit(ref.time_s, ref.wire_x, 1)
        df.loc[idx, "lin_resid_px"] = inner.wire_x - np.polyval(p, inner.time_s)
        df.loc[idx, "flag_linear"] = df.loc[idx, "lin_resid_px"].abs() > linear_px
    df["anomaly"] = df[["flag_lost", "flag_jump", "flag_residual", "flag_linear", "flag_speed"]].any(axis=1)
    return df


FLAG_COLUMNS = ["flag_lost", "flag_jump", "flag_residual", "flag_linear", "flag_speed", "flag_lag"]


def flag_wire_vs_nozzle(df: pd.DataFrame, band_top: int, y_ref: float, lag_tol_px: float) -> pd.DataFrame:
    """Wire vs nozzle (wire guide) check — the lag concept of source [2] of the thesis.

    wire_x_coil   = wire x extrapolated to the top of the band (where the wire meets the coil)
    lag_px        = wire_x_coil - nozzle_x          (how far the laid wire trails the guide)
    lag_angle_deg = atan(wire tilt)                 (lag angle of the free wire span)
    In a healthy layer the lag is ~constant. When the wire catches on the winding the guide
    keeps moving but the contact point does not, so |lag - median(lag in layer)| grows.
    """
    df["wire_x_coil"] = df.wire_x + df.wire_tilt_px_per_row * (band_top - y_ref)
    df["lag_px"] = df.wire_x_coil - df.nozzle_x
    df["lag_angle_deg"] = np.degrees(np.arctan(df.wire_tilt_px_per_row))
    df["lag_dev_px"] = np.nan
    df["flag_lag"] = False
    for _, g in df[df.winding_layer].groupby("layer"):
        dev = g.lag_px - g.lag_px.median()
        df.loc[g.index, "lag_dev_px"] = dev
        df.loc[g.index, "flag_lag"] = dev.abs() > lag_tol_px
    df["anomaly"] = df[FLAG_COLUMNS].any(axis=1)
    return df


def anomaly_events(df: pd.DataFrame, fps: float, min_gap_s: float = 0.3) -> pd.DataFrame:
    """Merge consecutive flagged frames into events (start/end time, worst deviation)."""
    f = df[df.anomaly]
    if f.empty:
        return pd.DataFrame(columns=["event", "t_start_s", "t_end_s", "duration_s", "layer", "pos_norm",
                                     "max_lin_resid_px", "min_speed_px_s", "max_speed_px_s", "flags", "in_winding_layer", "class"])
    groups = (f.time_s.diff() > min_gap_s).cumsum()
    rows = []
    for k, g in f.groupby(groups):
        flags = [c.replace("flag_", "") for c in FLAG_COLUMNS if c in g and g[c].any()]
        rows.append({
            "event": int(k) + 1,
            "t_start_s": round(g.time_s.iloc[0], 2), "t_end_s": round(g.time_s.iloc[-1], 2),
            "duration_s": round(g.time_s.iloc[-1] - g.time_s.iloc[0] + 1 / fps, 2),
            "layer": int(g.layer.mode().iloc[0]),
            "pos_norm": round(float(g.wire_pos_norm.median()), 3),
            "max_lin_resid_px": round(float(g.lin_resid_px.abs().max()), 2) if g.lin_resid_px.notna().any() else np.nan,
            "min_speed_px_s": round(float(g.local_speed_px_s.min()), 1) if g.local_speed_px_s.notna().any() else np.nan,
            "max_speed_px_s": round(float(g.local_speed_px_s.max()), 1) if g.local_speed_px_s.notna().any() else np.nan,
            "max_lag_dev_px": round(float(g.lag_dev_px.abs().max()), 1)
            if "lag_dev_px" in g and g.lag_dev_px.notna().any() else np.nan,
            "flags": "+".join(flags),
            "in_winding_layer": bool(g.winding_layer.any()) if "winding_layer" in g else False,
        })
    ev = pd.DataFrame(rows)
    ev["class"] = ev.apply(classify_event, axis=1)
    return ev


def classify_event(e: pd.Series, min_defect_s: float = 0.3, edge: float = 0.05) -> str:
    """displacement_defect: inside a winding layer, lasts >= min_defect_s and the laid wire deviates
                            from the guide (lag) or from the straight traverse (linear);
       tracking_artifact:   only frame-to-frame jumps / outliers, or outside winding layers
                            (turnaround at a flange, where the wire merges with the flange edge);
       flange_turnaround:   at a flange (pos < edge or > 1 - edge): the guide reverses there and
                            the wire merges with the flange edge; reported, not counted as a defect;
       minor:               short speed fluctuation inside a layer."""
    flags = set(str(e["flags"]).split("+"))   # not e.flags: that is pandas Series.flags
    if not e.in_winding_layer or flags <= {"jump", "residual", "lost"}:
        return "tracking_artifact"
    pos = e.get("pos_norm", 0.5)
    if pd.notna(pos) and (pos < edge or pos > 1 - edge):
        return "flange_turnaround"
    if e.duration_s >= min_defect_s and flags & {"lag", "linear"}:
        return "displacement_defect"
    return "minor"


def layer_summary(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    rows = []
    for layer, g in df.groupby("layer"):
        g = g.dropna(subset=["wire_x"])
        if len(g) < 5:
            continue
        t, xn = g["time_s"].to_numpy(), g["wire_pos_norm"].to_numpy()
        slope, icpt = np.polyfit(t, xn, 1)
        rows.append({
            "layer": layer,
            "t_start_s": round(t[0], 2), "t_end_s": round(t[-1], 2), "duration_s": round(t[-1] - t[0], 2),
            "pos_start": round(xn[0], 3), "pos_end": round(xn[-1], 3),
            "coverage": round(xn.max() - xn.min(), 3),
            "traverse_speed_norm_per_s": round(slope, 4),
            "linearity_rms": round(float(np.sqrt(np.mean((xn - (slope * t + icpt)) ** 2))), 4),
            "anomaly_frames": int(df.loc[df.layer == layer, "anomaly"].sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs

def plot(df: pd.DataFrame, slot: tuple[float, float], out: Path, title: str) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1, 1]})
    ax = axes[0]
    ax.axhline(slot[0], color="0.5", lw=1, ls="--", label="slot edges")
    ax.axhline(slot[1], color="0.5", lw=1, ls="--")
    if df.nozzle_x.notna().any():
        ax.plot(df.time_s, df.nozzle_x, lw=1, color="#a0aec0", label="nozzle (guide) x")
    ax.plot(df.time_s, df.wire_x, ".", ms=2, color="#2b6cb0", label="wire x (per frame)")
    ax.plot(df.time_s, df.wire_x_smooth, lw=1, color="#1a202c", label="running median")
    a = df[df.anomaly & ~df.flag_lost]
    ax.plot(a.time_s, a.wire_x, "o", ms=4, mfc="none", color="#c53030", label="flagged")
    for t in df.loc[df.layer.diff() > 0, "time_s"]:
        ax.axvline(t, color="#dd6b20", lw=0.8, alpha=0.7)
    ax.set_ylabel("x, px")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)

    axes[1].plot(df.time_s, df.lin_resid_px, lw=0.8, color="#2b6cb0")
    axes[1].set_ylabel("dev. from\nlayer line, px")
    axes[2].plot(df.time_s, df.local_speed_px_s, lw=0.8, color="#2f855a")
    axes[2].set_ylabel("local speed,\npx/s")
    if "lag_dev_px" in df:
        axes[3].plot(df.time_s, df.lag_dev_px, lw=0.8, color="#c53030")
    axes[3].set_ylabel("wire − nozzle,\ndev. from layer\nmedian, px")
    for a_ in axes[1:]:
        ff = df[df.anomaly & df.winding_layer]
        a_.scatter(ff.time_s, np.zeros(len(ff)), s=4, color="#c53030", zorder=3)
    axes[3].set_xlabel("time, s")
    for a_ in axes:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def overlay_samples(video: Path, df: pd.DataFrame, band: tuple[int, int], slot: tuple[float, float],
                    y_ref: float, out: Path, n: int = 8, band_x: tuple[int, int] | None = None) -> None:
    cap = open_video(str(video))
    idx = np.linspace(0, len(df) - 1, n, dtype=int)
    tiles = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        if band_x:
            f = np.ascontiguousarray(f[:, band_x[0]:band_x[1]])
        y0, y1 = band
        cv2.rectangle(f, (int(slot[0]), y0), (int(slot[1]), y1), (0, 200, 255), 1)
        r = df.iloc[i]
        if not np.isnan(r.wire_x):
            for y in (y0, y1):
                x = r.wire_x + r.wire_tilt_px_per_row * (y - y_ref)
                cv2.circle(f, (int(round(x)), y), 3, (0, 0, 255), -1)
            cv2.line(f, (int(round(r.wire_x + r.wire_tilt_px_per_row * (y0 - y_ref))), y0),
                     (int(round(r.wire_x + r.wire_tilt_px_per_row * (y1 - y_ref))), y1), (0, 0, 255), 1)
        crop = f[max(0, y0 - 450): min(f.shape[0], y1 + 60)]
        cv2.putText(crop, f"{r.time_s:.1f}s L{int(r.layer)}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        tiles.append(crop)
    cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(tiles))


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--video-id", required=True)
    p.add_argument("--band-y", nargs=2, type=int, default=[560, 645],
                   help="Rows (y0 y1) between coil body and nozzle tip where the wire is visible on a dark background.")
    p.add_argument("--min-strength", type=float, default=12.0, help="Min background-subtracted peak brightness.")
    p.add_argument("--jump-px", type=float, default=6.0, help="Frame-to-frame jump treated as anomaly.")
    p.add_argument("--resid-px", type=float, default=4.0, help="Deviation from running median treated as anomaly.")
    p.add_argument("--min-layer-coverage", type=float, default=0.8, help="Fraction of slot a winding layer must cover.")
    p.add_argument("--min-layer-s", type=float, default=6.0, help="Min duration of a winding layer, s.")
    p.add_argument("--linear-px", type=float, default=2.0, help="Max deviation from the layer's straight line, px.")
    p.add_argument("--speed-tol", type=float, default=0.5, help="Max relative deviation of local traverse speed.")
    p.add_argument("--nozzle-band-y", nargs=2, type=int, default=None,
                   help="Rows (y0 y1) crossing the brass nozzle body; enables the wire-vs-nozzle (lag) check.")
    p.add_argument("--lag-tol-px", type=float, default=5.0,
                   help="Max deviation of (wire - nozzle) from its layer median, px.")
    p.add_argument("--band-x", nargs=2, type=int, default=None,
                   help="Columns (x0 x1) around the coil slot; needed on wide shots. Output x is relative to x0.")
    p.add_argument("--k", type=float, default=None,
                   help="mm per px. If given, anomaly thresholds are set in mm (TrackerParams.from_mm) "
                        "and the *-px options are ignored.")
    p.add_argument("--tables-dir", type=Path, default=Path("outputs/tables"))
    p.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()

    if args.k:
        prm = TrackerParams.from_mm(args.k, min_strength=args.min_strength,
                                    min_layer_coverage=args.min_layer_coverage, min_layer_s=args.min_layer_s,
                                    speed_tol=args.speed_tol)
    else:
        prm = TrackerParams(args.min_strength, args.jump_px, args.resid_px, args.min_layer_coverage,
                            args.min_layer_s, args.linear_px, args.speed_tol, args.lag_tol_px)
    track_video(args.video, args.video_id, tuple(args.band_y),
                tuple(args.nozzle_band_y) if args.nozzle_band_y else None,
                tuple(args.band_x) if args.band_x else None, prm, args.tables_dir, args.figures_dir)


# Physical anomaly thresholds. The px defaults above were tuned on T02_15cm_003
# (k ~ 0.098 mm/px): 6 px ~ 0.6 mm, 4 px ~ 0.4 mm, 2 px ~ 0.2 mm, 5 px ~ 0.5 mm.
THRESHOLDS_MM = {"jump": 0.6, "resid": 0.4, "linear": 0.2, "lag": 0.5}


@dataclass
class TrackerParams:
    min_strength: float = 12.0
    jump_px: float = 6.0
    resid_px: float = 4.0
    min_layer_coverage: float = 0.8
    min_layer_s: float = 6.0
    linear_px: float = 2.0
    speed_tol: float = 0.5
    lag_tol_px: float = 5.0

    @classmethod
    def from_mm(cls, k_mm_per_px: float, **kw) -> "TrackerParams":
        """Thresholds defined in mm (THRESHOLDS_MM), converted to px for this pixel scale k."""
        t = {name: v / k_mm_per_px for name, v in THRESHOLDS_MM.items()}
        return cls(jump_px=t["jump"], resid_px=t["resid"], linear_px=t["linear"], lag_tol_px=t["lag"], **kw)


def track_video(video: Path, video_id: str, band_y: tuple[int, int],
                nozzle_band: tuple[int, int] | None = None, band_x: tuple[int, int] | None = None,
                prm: TrackerParams = TrackerParams(), tables_dir: Path | None = Path("outputs/tables"),
                figures_dir: Path | None = Path("outputs/figures"), verbose: bool = True) -> dict:
    """Run the whole tracker on one video. Returns dict(track, layers, events, slot, fps)."""
    y0, y1 = band_y
    bands, fps, nozzle_x = read_band(video, y0, y1, nozzle_band, band_x)
    n = len(bands)
    if verbose:
        print(f"Read {n} frames, {fps:.2f} fps, band y {y0}:{y1}" + (f", x {band_x[0]}:{band_x[1]}" if band_x else ""))

    sample = bands[np.linspace(0, n - 1, min(n, 300), dtype=int)]
    background = np.median(sample, axis=0)
    slot = find_slot_edges(background)
    if verbose:
        print(f"Slot edges: x = {slot[0]:.1f} .. {slot[1]:.1f}  (width {slot[1] - slot[0]:.1f} px)")

    x_lo, x_hi = max(0, int(np.floor(slot[0])) - 4), min(bands.shape[2], int(np.ceil(slot[1])) + 4)
    ys = np.arange(y0, y1, dtype=float)
    y_ref = (y0 + y1) / 2
    rows = []
    for i in range(n):
        res = np.clip(bands[i] - background, 0, None)
        r = track_frame(res, x_lo, x_hi, ys, y_ref, prm.min_strength)
        r["frame"] = i
        rows.append(r)

    df = pd.DataFrame(rows)
    df.insert(1, "time_s", df.frame / fps)
    df["nozzle_x"] = nozzle_x
    df["wire_pos_norm"] = (df.wire_x - slot[0]) / (slot[1] - slot[0])
    df["layer"] = segment_layers(df.wire_x.to_numpy(), fps)
    df = flag_anomalies(df, fps, prm.jump_px, prm.resid_px)
    df = flag_traverse_irregularity(df, fps, prm.min_layer_coverage, prm.min_layer_s,
                                    prm.linear_px, prm.speed_tol)
    if nozzle_band:
        df = flag_wire_vs_nozzle(df, y0, y_ref, prm.lag_tol_px)
    layers = layer_summary(df, fps)
    if not layers.empty:
        layers["winding_layer"] = layers.layer.map(df.groupby("layer").winding_layer.any())
    events = anomaly_events(df, fps)

    if tables_dir is not None:
        tables_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(tables_dir / f"wire_track_{video_id}.csv", index=False, encoding="utf-8-sig")
        layers.to_csv(tables_dir / f"wire_layers_{video_id}.csv", index=False, encoding="utf-8-sig")
        events.to_csv(tables_dir / f"wire_events_{video_id}.csv", index=False, encoding="utf-8-sig")
    if figures_dir is not None:
        plot(df, slot, figures_dir / f"wire_track_{video_id}.png", f"{video_id}: wire x in slot")
        overlay_samples(video, df, (y0, y1), slot, y_ref, figures_dir / f"wire_overlay_{video_id}.jpg",
                        band_x=band_x)

    if verbose:
        lost = df.flag_lost.mean()
        print(f"Tracked: {(~df.flag_lost).sum()}/{n} frames (lost {lost:.1%}); median SNR {df.snr.median():.1f}")
        print(f"Anomaly frames: {df.anomaly.sum()}")
        print(f"Layers detected: {df.layer.nunique()}")
        print(layers.to_string(index=False))
        print(f"Anomaly events: {len(events)}")
        if len(events):
            print(events.to_string(index=False))
        if tables_dir is not None:
            print(f"Saved tables to {tables_dir}, figures to {figures_dir}")
    return {"track": df, "layers": layers, "events": events, "slot": slot, "fps": fps}


if __name__ == "__main__":
    main()
