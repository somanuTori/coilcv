"""Process parameters measured from the wire track and checked against the test log.

Independent measurements from the video only:
  * f_rev  - spindle revolution frequency = dominant frequency of the small periodic wobble
             of the wire position inside a winding layer (one wobble per revolution)
  * v      - traverse speed of the laid wire, px/s (straight-line fit of the layer)
  * pitch  - p = v / f_rev, px per turn
  * k_pitch- pixel scale from the pitch, assuming tight winding (pitch = d_D): k = d_D / p
  * N_layer- turns per layer = slot width / pitch
Compared with the log: spindle speed (rpm), turns per layer, number of layers, slot width.

Usage:
    python -m src.analysis.process_check --track outputs/tables/wire_track_D01_T02_15cm_003.csv \
        --rpm 300 --turns-per-layer 55.5 --layers 2 --d-wire 0.2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch, detrend


def spindle_frequency(track: pd.DataFrame, fps: float, expected_rpm: float | None = None,
                      f_range: tuple[float, float] = (0.5, 15.0)) -> tuple[float, list[float]]:
    """Median over winding layers of the wobble peak frequency (Hz). Defect frames are excluded."""
    peaks = []
    for _, g in track[track.winding_layer].groupby("layer"):
        g = g[~g.anomaly] if "anomaly" in g else g
        x = g.wire_x.interpolate().dropna().to_numpy()
        if len(x) < 4 * fps:
            continue
        x = detrend(x)
        f, P = welch(x, fs=fps, nperseg=min(len(x), int(8 * fps)))
        lo, hi = f_range
        if expected_rpm:
            fe = expected_rpm / 60
            lo, hi = max(lo, 0.6 * fe), min(hi, 1.4 * fe)
        m = (f >= lo) & (f <= hi)
        if m.any():
            peaks.append(float(f[m][P[m].argmax()]))
    return (float(np.median(peaks)) if peaks else float("nan")), peaks


def traverse_speed(track: pd.DataFrame) -> float:
    """Median |slope| (px/s) of the straight-line fit of each winding layer (normal frames only)."""
    s = []
    for _, g in track[track.winding_layer].groupby("layer"):
        g = g[~g.anomaly].dropna(subset=["wire_x"])
        if len(g) > 20:
            s.append(abs(np.polyfit(g.time_s, g.wire_x, 1)[0]))
    return float(np.median(s)) if s else float("nan")


def process_metrics(track: pd.DataFrame, fps: float, slot_px: float, d_wire_mm: float,
                    rpm_log: float | None = None, turns_per_layer_log: float | None = None,
                    layers_log: float | None = None, slot_mm_log: float | None = None) -> pd.DataFrame:
    f_rev, per_layer = spindle_frequency(track, fps, rpm_log)
    f_rev_free, _ = spindle_frequency(track, fps, None)
    v = traverse_speed(track)
    pitch = v / f_rev if f_rev else float("nan")
    n_layers = int(track.loc[track.winding_layer, "layer"].nunique())
    k_pitch = d_wire_mm / pitch
    rpm_traverse = float("nan")
    if slot_mm_log:
        k_slot = slot_mm_log / slot_px
        rpm_traverse = v * k_slot / d_wire_mm * 60          # f_rev = v[mm/s] / pitch, pitch = d_D
    rows = [
        ("spindle speed, rpm", f_rev * 60, rpm_log, "wobble spectrum (search ±40% around log value)"),
        ("spindle speed, rpm (blind search)", f_rev_free * 60, rpm_log, "wobble spectrum 0.5-15 Hz"),
        ("spindle speed, rpm (from traverse)", rpm_traverse, rpm_log,
         "v[px/s] x (slot_mm/slot_px) / d_D x 60"),
        ("winding layers", n_layers, layers_log, "full traverses flange to flange"),
        ("traverse speed, px/s", v, None, "straight-line fit per layer"),
        ("pitch, px/turn", pitch, None, "v / f_rev"),
        ("turns per layer", slot_px / pitch, turns_per_layer_log, "slot width / pitch"),
        ("k from pitch, mm/px", k_pitch, None, "d_D / pitch (tight winding)"),
        ("slot width, mm", slot_px * k_pitch, slot_mm_log, "slot px x k_pitch"),
    ]
    df = pd.DataFrame(rows, columns=["quantity", "video", "log", "method"])
    df["diff_%"] = np.where(pd.notna(df.log) & (df.log != 0),
                            (df.video - df.log) / df.log.replace(0, np.nan) * 100, np.nan)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--slot-px", type=float, default=None, help="default: from wire_pos_norm in the track")
    ap.add_argument("--d-wire", type=float, default=0.2)
    ap.add_argument("--rpm", type=float, default=None)
    ap.add_argument("--turns-per-layer", type=float, default=None)
    ap.add_argument("--layers", type=float, default=None)
    ap.add_argument("--slot-mm", type=float, default=None)
    a = ap.parse_args()
    tr = pd.read_csv(a.track)
    fps = a.fps or 1 / np.median(np.diff(tr.time_s))
    slot_px = a.slot_px
    if slot_px is None:
        g = tr.dropna(subset=["wire_x", "wire_pos_norm"])
        slot_px = float(np.polyfit(g.wire_pos_norm, g.wire_x, 1)[0])
    print(process_metrics(tr, fps, slot_px, a.d_wire, a.rpm, a.turns_per_layer, a.layers, a.slot_mm)
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
