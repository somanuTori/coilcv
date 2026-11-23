"""Checks of the reference gap-detection implementation against known geometry.

Run:  python -m pytest tests -q        (or: python tests/test_gap_detection.py)

A synthetic ROI is drawn with wires of known diameter (d_px) and known positions,
so the true gap G_i is known exactly and the error of the thesis method can be measured.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vision import gap_detection as gd  # noqa: E402


K = 0.02      # mm/px  (thesis eq. 53 / 58 value)
D = 0.20      # mm     (thesis wire diameter)
D_PX = D / K  # 10 px per wire, the thesis minimum (52)-(53)


def synth_layer(centres_x, d_px=D_PX, width=None, height=40, y_c=22, noise=0.0, blur=0, flatten=1.0, seed=0):
    """Bright wires on a dark background plate with the previous layer below them.

    flatten < 1 makes a 'racetrack' cross-section (height = flatten * d_px).
    Drawn at 8x and downsampled, so edges are anti-aliased like a real camera image.
    """
    s = 8
    width = width or int(max(centres_x) + d_px + 6)
    img = np.full((height * s, width * s), 30, np.uint8)
    r = d_px / 2
    for xc in centres_x:
        cv2.ellipse(img, (int(round(xc * s)), int(round(y_c * s))),
                    (int(round(r * s)), int(round(r * flatten * s))), 0, 0, 360, 210, -1)
    img[int((y_c + 2) * s):, :] = 210          # previous layer / bobbin under the turns
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img = np.clip(img + np.random.default_rng(seed).normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def params(**kw):
    return gd.Params(k=K, d_wire=D, g_max=0.042, median_k=3, **kw)


# ------------------------------------------------------------------ single equations

def test_eq40_intersection_matches_closed_form():
    l1 = gd.Bisector(mx=0.0, my=0.0, k_perp=1.0)       # y = x
    l2 = gd.Bisector(mx=4.0, my=0.0, k_perp=-1.0)      # y = -(x-4)
    x, y = gd.intersect(l1, l2)
    assert math.isclose(x, 2.0) and math.isclose(y, 2.0)


def test_bisectors_of_two_chords_meet_at_circle_centre():
    cx, cy, r = 10.0, 20.0, 5.0
    t1 = gd.Extremum(cx - r, cy, "T")
    v = gd.Extremum(cx, cy - r, "V")
    t2 = gd.Extremum(cx + r, cy, "T")
    (x, y, _), = gd.wire_centres([t1, v, t2])
    assert math.isclose(x, cx, abs_tol=1e-9) and math.isclose(y, cy, abs_tol=1e-9)


def test_eq26_expansion_radius():
    d_px, m = gd.expansion_radius(0.2, 0.02)
    assert math.isclose(d_px, 10.0) and m == 3


def test_eq72_uses_n_minus_2():
    g = gd.gaps([(0, 0, 0), (10, 0, 0), (21, 0, 0), (30, 0, 0)], k=0.02, d_wire_mm=0.2)
    st = gd.defect_stats(g, 0.2, 0.042)
    G = np.array([0.0, 0.02, -0.02])
    assert math.isclose(st["sigma_G_mm"], G.std(ddof=1), rel_tol=1e-9)   # n-1 gaps, divisor n-2
    assert math.isclose(st["K_G"], st["sigma_G_mm"] / 0.2)


def test_slice_gray_output_is_monotonic_per_slice():
    rng = np.random.default_rng(1)
    img = rng.integers(40, 120, (40, 30)).astype(float)
    out = gd.slice_gray_equalize(img, n=4)
    for s in range(4):
        a, b = img[s * 10:(s + 1) * 10].ravel(), out[s * 10:(s + 1) * 10].ravel()
        order = np.argsort(a, kind="stable")
        assert np.all(np.diff(b[order]) >= 0)
        assert b.max() == 255


# ------------------------------------------------------------------ full pipeline

def _run(img, **kw):
    return gd.run(img, params(**kw))


def test_tight_winding_gives_zero_gap():
    xs = [8 + i * D_PX for i in range(8)]
    r = _run(synth_layer(xs))
    assert r.stats["n_centres"] >= 6
    assert abs(r.stats["G_mean_mm"]) < 0.01            # < 0.5 px
    assert r.stats["defects"] == 0


def test_known_gap_is_detected_and_measured():
    gap_px = 4.0                                        # true G = 0.08 mm > G_max = 0.042
    xs = [8 + i * D_PX for i in range(4)] + [8 + 4 * D_PX + gap_px + i * D_PX for i in range(4)]
    r = _run(synth_layer(xs))
    g = r.gaps
    worst = g.loc[g.G_mm.idxmax()]
    assert r.stats["defects"] == 1
    assert abs(worst.G_mm - gap_px * K) < 0.02         # within +/-1 px
    true_x = 0.5 * (xs[3] + xs[4])
    assert abs(0.5 * (worst.x_c_i + worst.x_c_i1) - true_x) < D_PX / 2


def test_noise_and_blur_do_not_create_false_defects():
    xs = [8 + i * D_PX for i in range(8)]
    for seed in range(5):
        r = _run(synth_layer(xs, noise=8, blur=0.7, seed=seed))
        assert r.stats["defects"] == 0, f"false defect, seed={seed}"


def test_two_px_per_wire_is_not_resolvable():
    """Current Day-1 videos have ~2 px per turn; the method must not report turns there."""
    d_px = 2.0
    k = D / d_px
    xs = [4 + i * d_px for i in range(20)]
    img = synth_layer(xs, d_px=d_px, height=12, y_c=6)
    r = gd.run(img, gd.Params(k=k, d_wire=D, g_max=0.042, median_k=3))
    assert r.d_px < 8 and r.stats.get("n_centres", 0) < len(xs) // 2


def test_flattened_wire_with_w_d():
    """(47): flattened wire, pitch = w_D; G must be measured against w_D, not d_D."""
    w_px = 12.0
    xs = [8 + i * w_px for i in range(7)]
    img = synth_layer([x for x in xs], d_px=w_px, flatten=0.6)
    r = gd.run(img, gd.Params(k=K, d_wire=D, w_wire=w_px * K, g_max=0.042, median_k=3))
    assert r.stats["n_centres"] >= 5
    assert abs(r.stats["G_mean_mm"]) < 0.02


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
