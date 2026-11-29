"""Reference implementation of the thesis gap-detection method.

Every function implements one block of the thesis text
("Відеосистема виявлення зазорів між витками під час намотування котушки") and is
labelled with the equation numbers it computes. Formulas are kept literal so the
numbers in the thesis can be reproduced from this file. Places where the thesis
leaves a choice open are marked "IMPLEMENTATION CHOICE" and listed in
docs/thesis_equation_map.md.

Pipeline (5):  Video -> ROI -> Preprocessing -> Contour Detection -> Center Extraction -> Gap Estimation

Usage (one frame of a video):
    python src/vision/gap_detection.py --video "data/raw_videos/.../IMG_9531 3.mov" --frame 2300 \
        --roi 150 90 120 120 --k 0.0976 --d-wire 0.2 --g-max 0.042 --video-id T02_15cm_003

Usage (an image):
    python src/vision/gap_detection.py --image some_frame.png --roi x0 y0 w h --k 0.02 --d-wire 0.2
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.utils.video_io import open_video


# =============================================================== Step 2. ROI, eq. (7)-(8)

def extract_roi(frame: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """(8) ROI = I[x0 : x0+w, y0 : y0+h]  (numpy order is [rows=y, cols=x])."""
    H, W = frame.shape[:2]                                   # (7) I(x,y), x=1..W, y=1..H
    if not (0 <= x0 < W and 0 <= y0 < H and w > 0 and h > 0 and x0 + w <= W and y0 + h <= H):
        raise ValueError(f"ROI {x0, y0, w, h} outside frame {W}x{H}")
    return frame[y0:y0 + h, x0:x0 + w]


# =============================================================== Step 3. Preprocessing, eq. (9)-(16)

def to_gray(roi_bgr: np.ndarray) -> np.ndarray:
    """(10) I_g = 0.299 R + 0.587 G + 0.114 B   (OpenCV stores channels as B, G, R)."""
    if roi_bgr.ndim == 2:
        return roi_bgr.astype(np.float64)
    b, g, r = (roi_bgr[..., i].astype(np.float64) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def slice_gray_equalize(gray: np.ndarray, n: int, l_min: int = 0, l_max: int = 255) -> np.ndarray:
    """Slice-gray equalisation, eq. (11)-(14).

    The ROI is split into n horizontal slices; every slice is equalised by its own histogram:
      (11) area_i  = (h/n) * w
      (12) P_{i,j} = L_{i,j} / area_i        L_{i,j} = number of pixels with grey level j in slice i
      (13) S_{i,k} = sum_{j=0..k} P_{i,j}
      (14) N_{i,k} = round[S_{i,k} (L_max - L_min + 1)]   new level for old level k
    IMPLEMENTATION CHOICE: (14) is applied literally with L_min=0, L_max=255 and the result
    is clipped to [L_min, L_max] (the formula gives 256 for the brightest level).
    The last slice takes the remainder rows when h is not divisible by n.
    """
    img = np.clip(np.rint(gray), l_min, l_max).astype(np.int64)
    h, w = img.shape
    out = np.empty_like(img)
    bounds = np.linspace(0, h, n + 1).astype(int)
    levels = l_max - l_min + 1
    for i in range(n):
        s = img[bounds[i]:bounds[i + 1]]
        if s.size == 0:
            continue
        area = s.size                                         # (11) = (h/n)*w for equal slices
        L = np.bincount((s - l_min).ravel(), minlength=levels)
        P = L / area                                          # (12)
        S = np.cumsum(P)                                      # (13)
        N = np.rint(S * (l_max - l_min + 1))                  # (14)
        N = np.clip(N, l_min, l_max).astype(np.int64)
        out[bounds[i]:bounds[i + 1]] = N[s - l_min]
    return out.astype(np.float64)


def median_filter(gray: np.ndarray, ksize: int = 5) -> np.ndarray:
    """(15) I_f(x,y) = median{ I_g(u,v) : (u,v) in Omega_{x,y} },  Omega = ksize x ksize (3 or 5)."""
    return cv2.medianBlur(np.clip(np.rint(gray), 0, 255).astype(np.uint8), ksize).astype(np.float64)


def binarize(filtered: np.ndarray, threshold: float | None = None, invert: bool = False) -> tuple[np.ndarray, float]:
    """(16) I_b = 1 if I_f >= T else 0.  T = Otsu threshold when not given.

    invert=True for a bright background behind a darker wire (then the wire is I_f < T).
    """
    u8 = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
    if threshold is None:
        threshold, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = (filtered >= threshold).astype(np.uint8)
    if invert:
        binary = 1 - binary
    return binary, float(threshold)


# =============================================================== Step 4. Contours, eq. (17)-(24)

def gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(17) G_x, G_y (Sobel);  (18) G = sqrt(Gx^2 + Gy^2);  (19) theta = arctan(Gy/Gx).

    Returned for reporting / figures; Canny (20) computes the same internally.
    """
    gx = cv2.Sobel(img.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def canny_edges(img: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    """(20) I_e = Canny(I, T_low, T_high) -> {0,1}."""
    u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return (cv2.Canny(u8, t_low, t_high) > 0).astype(np.uint8)


def contour_points(edges: np.ndarray) -> np.ndarray:
    """(21) P = {(x_j, y_j) | I_e(x_j, y_j) = 1}  -> array of (x, y)."""
    ys, xs = np.nonzero(edges)
    return np.column_stack([xs, ys])


def top_contour(points: np.ndarray, width: int) -> np.ndarray:
    """(23) y_top(x) = min{y : (x,y) in P}  for every column x that has an edge point.

    Returns Gamma (27) as an (N, 2) float array of (x, y_top), ordered by x.
    """
    y_top = np.full(width, np.nan)
    for x, y in points:
        if np.isnan(y_top[x]) or y < y_top[x]:
            y_top[x] = y
    xs = np.nonzero(~np.isnan(y_top))[0]
    return np.column_stack([xs, y_top[xs]]).astype(np.float64)


def bottom_contour(points: np.ndarray, width: int) -> np.ndarray:
    """(24) y_bottom(x) = max{y : (x,y) in P}."""
    y_bot = np.full(width, np.nan)
    for x, y in points:
        if np.isnan(y_bot[x]) or y > y_bot[x]:
            y_bot[x] = y
    xs = np.nonzero(~np.isnan(y_bot))[0]
    return np.column_stack([xs, y_bot[xs]]).astype(np.float64)


# =============================================================== Step 5. Centres, eq. (25)-(43)

def expansion_radius(d_wire_mm: float, k_mm_per_px: float) -> tuple[float, int]:
    """(25) d_px = d_D / k;   (26) m = floor(d_px / 3)   (at least 1)."""
    d_px = d_wire_mm / k_mm_per_px
    return d_px, max(1, math.floor(d_px / 3))


def find_extrema(gamma: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices V (30) and troughs T (31) of the top contour, eq. (28)-(29).

    Image y points down, so a wire top (vertex) has the SMALLEST y:
      (28) vertex:  y_i <= y_{i-r} and y_i <= y_{i+r},  r = 1..m
      (29) trough:  y_i >= y_{i-r} and y_i >= y_{i+r},  r = 1..m
    Points that satisfy both (flat plateau with no shape) are discarded.
    A run of adjacent qualifying points is replaced by its median point (thesis, after (31)).
    Only points with m neighbours on both sides are tested.
    """
    y = gamma[:, 1]
    n = len(y)
    is_v = np.zeros(n, bool)
    is_t = np.zeros(n, bool)
    for i in range(m, n - m):
        nb = np.r_[y[i - m:i], y[i + 1:i + m + 1]]
        v = np.all(y[i] <= nb)
        t = np.all(y[i] >= nb)
        if v and t:
            continue
        is_v[i], is_t[i] = v, t

    def groups_to_medians(mask: np.ndarray) -> np.ndarray:
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            return np.empty((0, 2))
        # adjacent = consecutive indices AND consecutive columns (no contour break between them)
        breaks = np.nonzero((np.diff(idx) > 1) | (np.diff(gamma[idx, 0]) > 1))[0] + 1
        pts = []
        for g in np.split(idx, breaks):
            pts.append(gamma[g[len(g) // 2]])
        return np.array(pts)

    return groups_to_medians(is_v), groups_to_medians(is_t)


@dataclass
class Extremum:
    x: float
    y: float
    kind: str  # "V" vertex (wire top) or "T" trough (between wires)


def merge_alternating(V: np.ndarray, T: np.ndarray) -> list[Extremum]:
    """Order V and T along x and enforce alternation V,T,V,T...

    IMPLEMENTATION CHOICE: if two extrema of the same kind follow each other, the more
    extreme one is kept (smaller y for V, larger y for T).
    """
    ext = [Extremum(x, y, "V") for x, y in V] + [Extremum(x, y, "T") for x, y in T]
    ext.sort(key=lambda e: e.x)
    out: list[Extremum] = []
    for e in ext:
        if out and out[-1].kind == e.kind:
            better = (e.y < out[-1].y) if e.kind == "V" else (e.y > out[-1].y)
            if better:
                out[-1] = e
            continue
        out.append(e)
    return out


def profile_type(ext: list[Extremum]) -> str:
    """Profile type by the first and last extremum (y axis pointing UP, i.e. V is 'high').

    W-type: V ... V   (starts high, ends high)     M-type: T ... T
    N-type: T ... V                                 inv-N-type: V ... T
    """
    if not ext:
        return "empty"
    a, b = ext[0].kind, ext[-1].kind
    return {("V", "V"): "W", ("T", "T"): "M", ("T", "V"): "N", ("V", "T"): "inv-N"}[(a, b)]


def remove_false_endpoints(ext: list[Extremum], x_min: float, x_max: float, m: int) -> tuple[list[Extremum], str]:
    """(32) Gamma* = RemoveFalseEndpoints(Gamma, V, T).

    IMPLEMENTATION CHOICE (thesis gives the idea, not the rules): a wire centre needs the
    triple T-V-T, so the cleaned profile must start and end with a trough.
      1. drop extrema closer than m px to the ROI border (cut by the ROI, not real);
      2. by profile type: W -> drop first and last V; N -> drop last V; inv-N -> drop first V;
         M -> keep (already T...T).
    Returns the cleaned list and the profile type before cleaning.
    """
    ext = [e for e in ext if x_min + m <= e.x <= x_max - m]
    ptype = profile_type(ext)
    if ptype in ("W", "inv-N") and ext:
        ext = ext[1:]
    if ptype in ("W", "N") and ext:
        ext = ext[:-1]
    return ext, ptype


@dataclass
class Bisector:
    """Mid-perpendicular of segment A_i B_i, eq. (33)-(37)."""
    mx: float
    my: float
    k_perp: float          # +/-inf when A_i B_i is horizontal (bisector is vertical)


def mid_perpendicular(a: Extremum, b: Extremum) -> Bisector:
    """(33) A_i, B_i;  (34) M_i = midpoint;  (35) k_i = (y_{i+1}-y_i)/(x_{i+1}-x_i);
    (36) k_perp = -1/k_i;  (37) y = k_perp (x - x_M) + y_M."""
    mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2                  # (34)
    dx, dy = b.x - a.x, b.y - a.y
    if dx == 0:
        return Bisector(mx, my, 0.0)                          # A_iB_i vertical -> bisector horizontal
    k = dy / dx                                               # (35)
    k_perp = math.inf if k == 0 else -1.0 / k                 # (36)
    return Bisector(mx, my, k_perp)


def intersect(l1: Bisector, l2: Bisector) -> tuple[float, float] | None:
    """(38) y = k1 (x - x1) + y1;  (39) y = k2 (x - x2) + y2;
    (40) x = (k1 x1 - y1 - k2 x2 + y2) / (k1 - k2);  (41) y = k1 (x - x1) + y1.
    Vertical bisectors (k = inf) are handled as x = x_M."""
    k1, x1, y1 = l1.k_perp, l1.mx, l1.my
    k2, x2, y2 = l2.k_perp, l2.mx, l2.my
    if math.isinf(k1) and math.isinf(k2):
        return None
    if math.isinf(k1):
        return x1, k2 * (x1 - x2) + y2
    if math.isinf(k2):
        return x2, k1 * (x2 - x1) + y1
    if k1 == k2:
        return None
    x = (k1 * x1 - y1 - k2 * x2 + y2) / (k1 - k2)             # (40)
    return x, k1 * (x - x1) + y1                              # (41)


def wire_centres(ext: list[Extremum]) -> list[tuple[float, float, int]]:
    """(42)-(43) C = {C_1..C_n}: for every vertex V with troughs on both sides (T, V, T)
    the centre is the intersection of the two adjacent mid-perpendiculars (T,V) and (V,T).
    Returns (x_c, y_c, index of the vertex in ext)."""
    out = []
    for i in range(1, len(ext) - 1):
        if ext[i].kind == "V" and ext[i - 1].kind == "T" and ext[i + 1].kind == "T":
            p = intersect(mid_perpendicular(ext[i - 1], ext[i]), mid_perpendicular(ext[i], ext[i + 1]))
            if p is not None:
                out.append((p[0], p[1], i))
    return out


# =============================================================== Gap estimation, eq. (44)-(47), (68)-(75)

def gaps(centres: list[tuple[float, float, int]], k: float, d_wire_mm: float,
         w_wire_mm: float | None = None) -> pd.DataFrame:
    """(44) s_i = sqrt((x_{i+1}-x_i)^2 + (y_{i+1}-y_i)^2);  (45) S_i = k s_i;
    (46) G_i = S_i - d_D;  (47) G_i = S_i - w_D for a flattened wire (w_wire_mm given)."""
    rows = []
    sub = w_wire_mm if w_wire_mm is not None else d_wire_mm
    for i in range(len(centres) - 1):
        (x1, y1, _), (x2, y2, _) = centres[i], centres[i + 1]
        s = math.hypot(x2 - x1, y2 - y1)                      # (44)
        S = k * s                                             # (45)
        rows.append({"pair": i + 1, "x_c_i": x1, "y_c_i": y1, "x_c_i1": x2, "y_c_i1": y2,
                     "s_px": s, "S_mm": S, "G_mm": S - sub})  # (46)/(47)
    return pd.DataFrame(rows)


def defect_stats(g: pd.DataFrame, d_wire_mm: float, g_max: float, g_target: float = 0.0) -> dict:
    """(69) D_i = 1 if G_i > G_max;  (70) G_max,ROI = max G_i;  (71) mean;  (72) sigma_G (1/(n-2));
    (73) K_G = sigma_G / d_D;  (75) e_i = G_i - G_target."""
    if g.empty:
        return {"n_centres": 0, "n_pairs": 0}
    G = g["G_mm"].to_numpy()
    g["D"] = (G > g_max).astype(int)                          # (69)
    g["e_mm"] = G - g_target                                  # (75)
    n = len(G) + 1                                            # n centres -> n-1 gaps
    mean = G.mean()                                           # (71)
    sigma = math.sqrt(((G - mean) ** 2).sum() / (n - 2)) if n > 2 else float("nan")   # (72)
    return {"n_centres": n, "n_pairs": n - 1, "G_max_ROI_mm": float(G.max()),         # (70)
            "G_mean_mm": float(mean), "sigma_G_mm": sigma, "K_G": sigma / d_wire_mm,   # (73)
            "defects": int(g["D"].sum())}


# =============================================================== Full pipeline

@dataclass
class Params:
    k: float                        # mm/px, eq. (48)
    d_wire: float                   # d_D, mm
    g_max: float                    # G_max, mm, eq. (4)/(60)
    w_wire: float | None = None     # w_D for flattened wire, eq. (47)
    g_target: float = 0.0           # G_target, eq. (75)
    slices: int = 0                 # n for slice-gray (11)-(14); 0 = skip
    median_k: int = 5               # Omega size, eq. (15)
    threshold: float | None = None  # T, eq. (16); None = Otsu
    invert: bool = False            # wire darker than background
    canny_low: float = 50
    canny_high: float = 150
    canny_on: str = "binary"        # "binary" (pipeline (9), Sun et al.) or "filtered" (literal eq. (20))


@dataclass
class Result:
    stages: dict = field(default_factory=dict)
    gamma: np.ndarray | None = None
    extrema: list = field(default_factory=list)
    profile: str = ""
    centres: list = field(default_factory=list)
    gaps: pd.DataFrame | None = None
    stats: dict = field(default_factory=dict)
    m: int = 0
    d_px: float = 0.0
    otsu_T: float = 0.0


def run(roi_bgr: np.ndarray, p: Params) -> Result:
    r = Result()
    gray = to_gray(roi_bgr)                                   # (10)
    r.stages["gray"] = gray
    if p.slices:
        gray = slice_gray_equalize(gray, p.slices)            # (11)-(14)
        r.stages["slice_gray"] = gray
    filt = median_filter(gray, p.median_k)                    # (15)
    r.stages["filtered"] = filt
    binary, r.otsu_T = binarize(filt, p.threshold, p.invert)  # (16)
    r.stages["binary"] = binary * 255
    src = binary * 255 if p.canny_on == "binary" else filt
    edges = canny_edges(src, p.canny_low, p.canny_high)       # (17)-(20)
    r.stages["edges"] = edges * 255
    pts = contour_points(edges)                               # (21)
    r.gamma = top_contour(pts, roi_bgr.shape[1])              # (23), (27)
    r.d_px, r.m = expansion_radius(p.d_wire, p.k)             # (25)-(26)
    V, T = find_extrema(r.gamma, r.m)                         # (28)-(31)
    ext = merge_alternating(V, T)
    w = roi_bgr.shape[1]
    r.extrema, r.profile = remove_false_endpoints(ext, 0, w - 1, r.m)   # (32)
    r.centres = wire_centres(r.extrema)                       # (33)-(43)
    r.gaps = gaps(r.centres, p.k, p.d_wire, p.w_wire)         # (44)-(47)
    r.stats = defect_stats(r.gaps, p.d_wire, p.g_max, p.g_target)       # (68)-(73), (75)
    return r


def report_rows(r: Result, frame_id: int | str) -> pd.DataFrame:
    """(74) Report = {frame_id, C_i, C_{i+1}, G_i, D_i}."""
    if r.gaps is None or r.gaps.empty:
        return pd.DataFrame(columns=["frame_id", "C_i", "C_i1", "G_i_mm", "D_i"])
    g = r.gaps
    return pd.DataFrame({
        "frame_id": frame_id,
        "C_i": [f"({a:.2f}, {b:.2f})" for a, b in zip(g.x_c_i, g.y_c_i)],
        "C_i1": [f"({a:.2f}, {b:.2f})" for a, b in zip(g.x_c_i1, g.y_c_i1)],
        "G_i_mm": g.G_mm.round(4), "D_i": g.D,
    })


def draw(roi_bgr: np.ndarray, r: Result, scale: int = 4) -> np.ndarray:
    img = cv2.resize(roi_bgr if roi_bgr.ndim == 3 else cv2.cvtColor(roi_bgr, cv2.COLOR_GRAY2BGR),
                     None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if r.gamma is not None:
        for x, y in r.gamma:
            cv2.circle(img, (int(x * scale + scale / 2), int(y * scale + scale / 2)), 1, (255, 255, 0), -1)
    for e in r.extrema:
        col = (0, 0, 255) if e.kind == "V" else (255, 0, 0)
        cv2.circle(img, (int(e.x * scale), int(e.y * scale)), 4, col, 1)
    for x, y, _ in r.centres:
        cv2.drawMarker(img, (int(x * scale), int(y * scale)), (0, 255, 0), cv2.MARKER_CROSS, 10, 2)
    if r.gaps is not None and not r.gaps.empty:
        for _, g in r.gaps[r.gaps.D == 1].iterrows():
            cv2.line(img, (int(g.x_c_i * scale), int(g.y_c_i * scale)),
                     (int(g.x_c_i1 * scale), int(g.y_c_i1 * scale)), (0, 0, 255), 2)
    return img


# =============================================================== CLI

def load_frame(args) -> np.ndarray:
    if args.image:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(args.image)
        return img
    cap = open_video(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {args.frame} of {args.video}")
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path)
    src.add_argument("--video", type=Path)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X0", "Y0", "W", "H"))
    ap.add_argument("--k", type=float, required=True,
                    help="mm per pixel, eq. (48); design value 0.02 (range 0.015-0.025), thesis 8.1.1")
    ap.add_argument("--d-wire", type=float, required=True, help="d_D, mm")
    ap.add_argument("--w-wire", type=float, default=None, help="w_D for flattened wire, mm (eq. 47)")
    ap.add_argument("--g-max", type=float, default=0.042, help="G_max, mm (eq. 61 default)")
    ap.add_argument("--g-target", type=float, default=0.0)
    ap.add_argument("--slices", type=int, default=0, help="n for slice-gray (11)-(14); 0 = off")
    ap.add_argument("--median", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--canny", nargs=2, type=float, default=[50, 150])
    ap.add_argument("--canny-on", choices=["binary", "filtered"], default="binary")
    ap.add_argument("--video-id", default="frame")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    frame = load_frame(args)
    roi = extract_roi(frame, *args.roi)
    p = Params(k=args.k, d_wire=args.d_wire, w_wire=args.w_wire, g_max=args.g_max, g_target=args.g_target,
               slices=args.slices, median_k=args.median, threshold=args.threshold, invert=args.invert,
               canny_low=args.canny[0], canny_high=args.canny[1], canny_on=args.canny_on)
    r = run(roi, p)

    tag = f"{args.video_id}_f{args.frame}" if args.video else args.video_id
    (args.out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "figures").mkdir(parents=True, exist_ok=True)
    rep = report_rows(r, args.frame if args.video else args.video_id)
    rep.to_csv(args.out_dir / "tables" / f"gap_report_{tag}.csv", index=False, encoding="utf-8-sig")
    stages = [cv2.cvtColor(np.clip(r.stages[s], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
              for s in ["gray", "filtered", "binary", "edges"]]
    stages = [cv2.resize(s, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST) for s in stages]
    cv2.imwrite(str(args.out_dir / "figures" / f"gap_stages_{tag}.png"), np.hstack(stages + [draw(roi, r)]))

    print(f"ROI {args.roi}  d_px={r.d_px:.2f}  m={r.m}  Otsu T={r.otsu_T:.1f}  profile={r.profile}")
    print(f"contour points: {0 if r.gamma is None else len(r.gamma)}  extrema: {len(r.extrema)}  "
          f"centres: {len(r.centres)}")
    for k_, v in r.stats.items():
        print(f"  {k_}: {v:.4f}" if isinstance(v, float) else f"  {k_}: {v}")
    if not 0.015 <= args.k <= 0.025:
        print(f"WARNING: k = {args.k} mm/px is outside the design range 0.015-0.025 (design k = 0.02, thesis 8.1.1).")
    if r.d_px < 8:
        print(f"WARNING: d_px = {r.d_px:.1f} < 8 px per wire - below the thesis requirement (52)-(53); "
              "contours of single turns are not resolvable, results are not reliable.")


if __name__ == "__main__":
    main()
