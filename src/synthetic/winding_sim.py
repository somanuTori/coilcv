"""Synthetic coil-winding videos with exact ground truth.

Why: new recordings are not possible, but the methods must be evaluated for camera setups
that were never filmed (other pixel scale k, blur, noise, glare) and for defects of known size.
The simulator reproduces the front view of the Day-1 recordings (D01_T02_15cm_003):

    flanges | copper winding in the slot | flanges          <- coil (axis horizontal)
              free wire span on dark background
                        brass nozzle (wire guide)

Model (all lengths in mm, converted to pixels with k = mm/px):
  * spindle speed n [rpm] -> f_rev = n/60; one turn per revolution; pitch = d_D (tight winding)
  * guide x_g(t): moves flange-to-flange at v = pitch * f_rev, dwells settle_s at each flange
  * laid position x_w(t) = x_g(t) - sign(v) * lag_mm + wobble_mm * sin(2*pi*f_rev*t)
  * defects:
      stall(t0, dur): the wire catches on the winding - x_w is held while the guide moves on,
                      then catches up with time constant tau_s
      gap(t0, extra_mm): the guide jumps forward by extra_mm -> one enlarged turn spacing
  * every revolution lays a turn at x_w -> list of turn centres = ground truth for gaps

Outputs (out_dir):
  video.mp4            rendered video
  ground_truth.csv     per frame: t, x_guide, x_wire (mm and px), layer, defect flag
  turns.csv            per turn: layer, x_mm, spacing to previous turn, true gap G
  setup.csv            one row in the same format as the user setup table (for the CLI)

Usage:
    python -m src.synthetic.winding_sim --out data/synthetic/demo --k 0.05 --stall 6.0 1.2
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


@dataclass
class SimConfig:
    # process
    d_wire_mm: float = 0.2
    turns_per_layer: int = 30
    layers: int = 2
    rpm: float = 300.0
    settle_s: float = 0.6
    lag_mm: float = 0.25
    wobble_mm: float = 0.01
    stalls: list = field(default_factory=list)   # [(t0_s, duration_s)]
    gaps: list = field(default_factory=list)     # [(t0_s, extra_mm)]
    tau_s: float = 0.15
    # camera
    k_mm_per_px: float = 0.05
    fps: float = 60.0
    blur_px: float = 0.8           # Gaussian sigma (defocus / motion)
    noise: float = 3.0             # grey-level std
    glare: float = 0.6             # 0..1 strength of the horizontal specular band
    jpeg_like: bool = True         # mild compression artefacts via mp4 encoding anyway
    seed: int = 0

    @property
    def slot_mm(self) -> float:
        return self.turns_per_layer * self.d_wire_mm

    @property
    def f_rev(self) -> float:
        return self.rpm / 60.0


# ------------------------------------------------------------------ kinematics

def simulate_kinematics(cfg: SimConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = cfg.d_wire_mm * cfg.f_rev                      # guide speed, mm/s
    t_layer = cfg.slot_mm / v
    lead_in = 1.0                                      # s of standing still before winding
    total = lead_in + cfg.layers * (t_layer + cfg.settle_s) + 1.0
    n = int(round(total * cfg.fps))
    t = np.arange(n) / cfg.fps

    r = cfg.d_wire_mm / 2
    x_lo, x_hi = r, cfg.slot_mm - r                    # centre of first / last turn
    xg = np.empty(n)
    layer = np.full(n, -1)
    direction = np.zeros(n)
    for i, ti in enumerate(t):
        tt = ti - lead_in
        if tt < 0:
            xg[i] = x_lo
            continue
        L = int(tt // (t_layer + cfg.settle_s))
        if L >= cfg.layers:
            xg[i] = x_lo if cfg.layers % 2 == 0 else x_hi
            continue
        tl = tt - L * (t_layer + cfg.settle_s)
        frac = min(tl / t_layer, 1.0) * (x_hi - x_lo) / (x_hi - x_lo + 1e-12)
        span = x_hi - x_lo
        pos = x_lo + min(tl * v, span)
        xg[i] = pos if L % 2 == 0 else x_hi - (pos - x_lo)
        layer[i] = L
        direction[i] = (1 if L % 2 == 0 else -1) if tl < t_layer else 0
    # gap defects: guide jumps forward
    offset = np.zeros(n)
    for t0, extra in cfg.gaps:
        i0 = int(t0 * cfg.fps)
        if 0 <= i0 < n and layer[i0] >= 0:
            L0 = layer[i0]
            sgn = 1 if L0 % 2 == 0 else -1
            m = (t >= t0) & (layer == L0)
            offset[m] += sgn * extra
    xg = np.clip(xg + offset, x_lo, x_hi)

    # laid position: trails the guide, wobble per revolution
    target = xg - np.sign(direction) * cfg.lag_mm + cfg.wobble_mm * np.sin(2 * np.pi * cfg.f_rev * t)
    target = np.clip(target, x_lo, x_hi)
    xw = target.copy()
    defect = np.zeros(n, dtype=int)
    hold = np.zeros(n, dtype=bool)
    for t0, dur in cfg.stalls:
        hold |= (t >= t0) & (t < t0 + dur)
    alpha = 1 - math.exp(-1 / (cfg.fps * cfg.tau_s))
    for i in range(1, n):
        if hold[i]:
            xw[i] = xw[i - 1]
            defect[i] = 1
        elif hold[i - 1] or abs(xw[i - 1] - target[i]) > 1e-3 and defect[i - 1]:
            xw[i] = xw[i - 1] + alpha * (target[i] - xw[i - 1])
            defect[i] = 2 if abs(xw[i] - target[i]) > 0.01 else 0
        else:
            xw[i] = target[i]
    for t0, extra in cfg.gaps:
        defect[(t >= t0) & (t < t0 + 1.0 / cfg.f_rev)] = 3

    gt = pd.DataFrame({"frame": np.arange(n), "time_s": t, "layer": layer, "x_guide_mm": xg,
                       "x_wire_mm": xw, "defect": defect})

    # turns: one per revolution while a layer is active
    rev_t = np.arange(lead_in, t[-1], 1 / cfg.f_rev)
    idx = np.clip(np.rint(rev_t * cfg.fps).astype(int), 0, n - 1)
    turns = pd.DataFrame({"time_s": rev_t, "layer": layer[idx], "x_mm": xw[idx]})
    turns = turns[turns.layer >= 0].reset_index(drop=True)
    turns["spacing_mm"] = turns.groupby("layer").x_mm.diff().abs()
    turns["gap_true_mm"] = turns.spacing_mm - cfg.d_wire_mm      # thesis eq. (46) on ground truth
    return gt, turns


# ------------------------------------------------------------------ rendering (front view)

@dataclass
class Layout:
    W: int
    H: int
    slot_x0: float      # px, left inner flange face
    coil_top: int
    coil_bot: int
    tip_y: int
    flange_w: int


def make_layout(cfg: SimConfig) -> Layout:
    k = cfg.k_mm_per_px
    slot_px = cfg.slot_mm / k
    flange_w = int(round(4.0 / k))              # 4 mm flanges
    margin = int(round(1.5 / k))
    W = int(slot_px + 2 * flange_w + 2 * margin)
    W += W % 2
    coil_h = int(round(8.0 / k))                 # visible coil height 8 mm
    gap_h = int(round(2.0 / k))                  # free wire span visible between coil and nozzle
    nozzle_h = int(round(3.0 / k))
    top = int(round(1.0 / k))
    H = top + coil_h + gap_h + nozzle_h + top
    H += H % 2
    return Layout(W, H, margin + flange_w, top, top + coil_h, top + coil_h + gap_h, flange_w)


def _static_background(cfg: SimConfig, lay: Layout, rng: np.random.Generator) -> np.ndarray:
    k = cfg.k_mm_per_px
    img = np.zeros((lay.H, lay.W, 3), np.float32)
    # dark textured foam background
    foam = cv2.GaussianBlur(rng.normal(0, 1, (lay.H, lay.W)).astype(np.float32), (0, 0), max(0.6 / k * 0.15, 1))
    img[:] = (40 + 12 * foam)[..., None] * np.array([1.0, 1.0, 1.15], np.float32)
    # flanges: brushed aluminium with vertical shading
    y = np.arange(lay.H, dtype=np.float32)
    shade = 150 + 40 * np.cos((y - lay.coil_top) / max(lay.coil_bot - lay.coil_top, 1) * np.pi)
    slot_px = cfg.slot_mm / k
    xl0, xl1 = lay.slot_x0 - lay.flange_w, lay.slot_x0
    xr0, xr1 = lay.slot_x0 + slot_px, lay.slot_x0 + slot_px + lay.flange_w
    fl_bot = lay.coil_bot + int(0.6 * (lay.tip_y - lay.coil_bot))
    for a, b in ((xl0, xl1), (xr0, xr1)):
        img[lay.coil_top - int(0.5 / k):fl_bot, int(round(a)):int(round(b))] = shade[lay.coil_top - int(0.5 / k):fl_bot, None, None]
    return img


def _glare(cfg: SimConfig, lay: Layout) -> np.ndarray:
    y = np.arange(lay.H, dtype=np.float32)
    yc = lay.coil_top + 0.62 * (lay.coil_bot - lay.coil_top)
    s = 0.12 * (lay.coil_bot - lay.coil_top)
    band = np.exp(-0.5 * ((y - yc) / s) ** 2)
    band[y > lay.coil_bot + 0.6 * (lay.tip_y - lay.coil_bot)] = 0
    # specular reflection only on the metal / copper (flange outer edge to flange outer edge)
    k = cfg.k_mm_per_px
    xmask = np.zeros(lay.W, np.float32)
    xmask[int(lay.slot_x0 - lay.flange_w):int(round(lay.slot_x0 + cfg.slot_mm / k + lay.flange_w))] = 1
    return (cfg.glare * 150 * band[:, None] * xmask[None, :])[..., None].astype(np.float32)


def render_video(cfg: SimConfig, gt: pd.DataFrame, turns: pd.DataFrame, path: Path) -> Layout:
    rng = np.random.default_rng(cfg.seed)
    k = cfg.k_mm_per_px
    lay = make_layout(cfg)
    base = _static_background(cfg, lay, rng)
    glare = _glare(cfg, lay)
    copper = np.array([40, 110, 190], np.float32)   # BGR
    brass = np.array([60, 170, 200], np.float32)
    wire_col = (110, 190, 235)
    wire_th = cfg.d_wire_mm / k
    S = 8                                           # sub-pixel drawing shift (cv2 'shift')
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cfg.fps, (lay.W, lay.H))
    turn_t = turns.time_s.to_numpy()
    turn_x = turns.x_mm.to_numpy()
    turn_L = turns.layer.to_numpy()
    x_px = lambda x_mm: lay.slot_x0 + x_mm / k

    for _, r in gt.iterrows():
        f = base.copy()
        # copper winding: fill the slot once the first layer started, texture = laid turns
        laid = turn_t <= r.time_s
        if laid.any():
            x0 = int(round(lay.slot_x0))
            x1 = int(round(x_px(cfg.slot_mm)))
            if turn_L[laid].max() == 0:            # first layer: only the wound part is copper
                xs = turn_x[laid]
                x0 = int(round(x_px(xs.min() - cfg.d_wire_mm / 2)))
                x1 = int(round(x_px(xs.max() + cfg.d_wire_mm / 2)))
            f[lay.coil_top:lay.coil_bot, x0:x1] = copper
            for xm, L in zip(turn_x[laid][-120:], turn_L[laid][-120:]):
                xx = int(round(x_px(xm)))
                f[lay.coil_top:lay.coil_bot, max(xx - 0, 0):xx + 1] *= 0.93
        f += glare
        # nozzle (brass cone) at the guide position
        xg = x_px(r.x_guide_mm)
        cone_h = int(round(1.2 / k))
        body_w = 2.6 / k
        pts = np.array([[xg - 0.15 / k, lay.tip_y], [xg + 0.15 / k, lay.tip_y],
                        [xg + body_w / 2, lay.tip_y + cone_h], [xg + body_w / 2, lay.H],
                        [xg - body_w / 2, lay.H], [xg - body_w / 2, lay.tip_y + cone_h]])
        cv2.fillPoly(f, [np.rint(pts * S).astype(np.int32)], brass.tolist(), lineType=cv2.LINE_AA, shift=3)
        # free wire span: contact point on the coil bottom -> nozzle tip
        xw = x_px(r.x_wire_mm)
        p1 = (int(round(xw * S)), int(round(lay.coil_bot * S)))
        p2 = (int(round(xg * S)), int(round(lay.tip_y * S)))
        cv2.line(f, p1, p2, wire_col, max(1, int(round(wire_th))), lineType=cv2.LINE_AA, shift=3)
        if wire_th < 1:                             # thinner than a pixel: fade
            pass
        if cfg.blur_px > 0:
            f = cv2.GaussianBlur(f, (0, 0), cfg.blur_px)
        f += rng.normal(0, cfg.noise, f.shape).astype(np.float32)
        vw.write(np.clip(f, 0, 255).astype(np.uint8))
    vw.release()
    return lay


# ------------------------------------------------------------------ rendering (profile view, thesis method)

def render_profile(centres_px: np.ndarray, d_px: float, height: int = 40, y_c: float = 22,
                   noise: float = 0.0, blur: float = 0.0, flatten: float = 1.0, glare: float = 0.0,
                   seed: int = 0) -> np.ndarray:
    """Silhouette of one layer against a background plate (thesis scheme (6)).

    centres_px: x of wire centres in px; drawn at 8x and area-downsampled (anti-aliasing).
    """
    s = 8
    width = int(max(centres_px) + d_px + 6)
    img = np.full((height * s, width * s), 30, np.uint8)
    r = d_px / 2
    for xc in centres_px:
        cv2.ellipse(img, (int(round(xc * s)), int(round(y_c * s))),
                    (int(round(r * s)), max(1, int(round(r * flatten * s)))), 0, 0, 360, 210, -1)
    img[int((y_c + 2) * s):, :] = 210
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    if glare:
        xx = np.arange(width, dtype=np.float32)
        img += glare * 80 * np.exp(-0.5 * ((xx - width * 0.4) / (width * 0.1)) ** 2)[None, :]
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ------------------------------------------------------------------ outputs

def tracker_geometry(cfg: SimConfig, lay: Layout) -> dict:
    """Band / nozzle rows to pass to wire_tracker for a rendered video."""
    k = cfg.k_mm_per_px
    gap = lay.tip_y - lay.coil_bot
    return {"band_y": [lay.coil_bot + max(1, int(0.1 * gap)), lay.coil_bot + int(0.55 * gap)],
            "nozzle_band_y": [lay.tip_y + int(round(1.4 / k)), lay.tip_y + int(round(2.4 / k))],
            "slot_x0_px": lay.slot_x0, "slot_px": cfg.slot_mm / k}


def write_outputs(cfg: SimConfig, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    gt, turns = simulate_kinematics(cfg)
    lay = render_video(cfg, gt, turns, out / "video.mp4")
    k = cfg.k_mm_per_px
    gt["x_guide_px"] = lay.slot_x0 + gt.x_guide_mm / k
    gt["x_wire_px"] = lay.slot_x0 + gt.x_wire_mm / k
    gt.to_csv(out / "ground_truth.csv", index=False)
    turns.to_csv(out / "turns.csv", index=False)
    geo = tracker_geometry(cfg, lay)
    meta = {"config": asdict(cfg), "layout": asdict(lay), "tracker": geo}
    (out / "sim_meta.json").write_text(json.dumps(meta, indent=2))
    setup = pd.DataFrame([{
        "video_file": "video.mp4", "video_id": out.name, "camera": "synthetic", "resolution": f"{lay.W}x{lay.H}",
        "fps": cfg.fps, "distance_cm": "", "zoom": "", "angle_deg": 90, "lighting": f"synthetic glare={cfg.glare}",
        "wire_diameter_mm": cfg.d_wire_mm, "slot_width_mm": cfg.slot_mm, "spindle_rpm": cfg.rpm,
        "turns_per_layer": cfg.turns_per_layer, "layers": cfg.layers,
        "band_y": " ".join(map(str, geo["band_y"])), "nozzle_band_y": " ".join(map(str, geo["nozzle_band_y"])),
        "band_x": "", "notes": "generated by src/synthetic/winding_sim.py"}])
    setup.to_csv(out / "setup.csv", index=False)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=float, default=0.05, help="mm per px")
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--rpm", type=float, default=300)
    ap.add_argument("--turns", type=int, default=30, help="turns per layer")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d-wire", type=float, default=0.2)
    ap.add_argument("--blur", type=float, default=0.8)
    ap.add_argument("--noise", type=float, default=3.0)
    ap.add_argument("--glare", type=float, default=0.6)
    ap.add_argument("--stall", nargs=2, type=float, action="append", default=[], metavar=("T0", "DUR"))
    ap.add_argument("--gap", nargs=2, type=float, action="append", default=[], metavar=("T0", "EXTRA_MM"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = SimConfig(d_wire_mm=a.d_wire, turns_per_layer=a.turns, layers=a.layers, rpm=a.rpm, k_mm_per_px=a.k,
                    fps=a.fps, blur_px=a.blur, noise=a.noise, glare=a.glare, stalls=a.stall, gaps=a.gap, seed=a.seed)
    meta = write_outputs(cfg, a.out)
    print(json.dumps(meta["tracker"], indent=1))
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
