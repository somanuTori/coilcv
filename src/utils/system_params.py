"""System parameter evaluation, thesis section 8, eq. (48)-(67).

Computes the same quantities as the thesis for two scenarios side by side:
  * "thesis"  - the example values used in the thesis text (reproduces its numbers);
  * "measured" - values measured on the project videos (or given on the command line).

Usage:
    python src/utils/system_params.py                      # both scenarios with defaults below
    python src/utils/system_params.py --L-mm 11.1 --P-px 113.7 --sigma-c 0.13 --fps 59.94 --rpm 318
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd


@dataclass
class Inputs:
    name: str
    L_mm: float          # real length of the calibration object, mm         (48)
    P_px: float          # the same length in pixels                          (48)
    d_wire_mm: float     # d_D                                                (52)
    sigma_c_px: float    # std of one centre coordinate, px                   (55)
    fps: float           # f_cam                                              (62)
    rpm: float           # n, spindle speed                                   (62)
    frames_per_rev_req: float = 3.0   # required frames per revolution       (66)


def evaluate(i: Inputs) -> dict:
    k = i.L_mm / i.P_px                                   # (48) k = L/P
    dL_1px = k                                            # (50)
    dL_quarter = 0.25 * k                                 # (51)
    N_D = i.d_wire_mm / k                                 # (52) N_D = d_D / k
    sigma_s = math.sqrt(2) * i.sigma_c_px                 # (55) sigma_s ~ sqrt(2) sigma_c
    sigma_S = k * sigma_s                                 # (56)
    delta = sigma_S / i.d_wire_mm * 100                   # (59)
    G_max_min = 3 * sigma_S                               # (60)-(61) G_max >= 3 sigma_S
    N_frame_rev = 60 * i.fps / i.rpm                      # (62)
    n_max_1 = 60 * i.fps                                  # (64) for N_frame/rev >= 1 (63)
    n_max_req = 60 * i.fps / i.frames_per_rev_req         # (66)-(67)
    return {
        "k_mm_per_px (48)": k,
        "dL_1px_mm (50)": dL_1px,
        "dL_0.25px_mm (51)": dL_quarter,
        "N_D_px_per_wire (52)": N_D,
        "N_D >= 8..10 ? (sec. 8.2)": "yes" if N_D >= 8 else "NO",
        "sigma_s_px (55)": sigma_s,
        "sigma_S_mm (56)": sigma_S,
        "delta_% (59)": delta,
        "G_max_min_mm (60)": G_max_min,
        "N_frame_per_rev (62)": N_frame_rev,
        "N_frame_per_rev >= 1 ? (63)": "yes" if N_frame_rev >= 1 else "NO",
        "n_max_rpm, 1 frame/rev (64)": n_max_1,
        f"n_max_rpm, {i.frames_per_rev_req:g} frames/rev (66)": n_max_req,
        "k_max for N_D=10, mm/px (49b)": k_max(i.d_wire_mm),
        "k within design range 0.015-0.025 ?": "yes" if K_RANGE[0] <= k <= K_RANGE[1] else "NO",
        "magnification needed for N_D=10, x": 10 / N_D,
    }


# DECIDED (2026-11-20, thesis 8.1.1): design scale k = 0.02 mm/px, eq. (49) k = 10/500.
# It follows from N_D >= 10 (49a)-(49b): k_max = d_D / 10. Allowed range 0.015-0.025 mm/px.
N_D_MIN = 10
K_DESIGN = 0.02
K_RANGE = (0.015, 0.025)


def k_max(d_wire_mm: float, n_d_min: float = N_D_MIN) -> float:
    """(49a)-(49b): N_D = d_D / k >= N_D,min  =>  k <= d_D / N_D,min."""
    return d_wire_mm / n_d_min


THESIS = Inputs("thesis design (k=0.02)", L_mm=10, P_px=500, d_wire_mm=0.20, sigma_c_px=0.5, fps=30, rpm=600)
# Rejected value from the old draft of (49), kept for comparison (N_D = 5 px < 8).
THESIS_049 = Inputs("rejected (k=0.04)", L_mm=10, P_px=250, d_wire_mm=0.20, sigma_c_px=0.5, fps=30, rpm=600)


def k_sweep(d_wire_mm: float = 0.20, sigma_c_px: float = 0.5, frame_px: int = 3840) -> pd.DataFrame:
    """Table of thesis 8.1.1: N_D, sigma_S, G_max,min and field of view for candidate k."""
    rows = []
    for k in (0.04, 0.025, 0.02, 0.015, 0.01):
        sS = k * math.sqrt(2) * sigma_c_px
        rows.append({"k_mm_per_px": k, "N_D_px": d_wire_mm / k, "sigma_S_mm": sS,
                     "G_max_min_mm": 3 * sS, "field_mm": k * frame_px,
                     "design": "yes" if k == K_DESIGN else ("in range" if K_RANGE[0] <= k <= K_RANGE[1] else "")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Camera model for the setup planner (coilcv-site Lab). Not a thesis equation: it predicts the
# pixel scale k of eq. (48) from the camera instead of measuring it from a calibration object.
#   thin lens:  m = f / (d - f),   k = p / m = p (d - f) / f      (p = effective pixel pitch,
#   d = object distance from the lens, f = focal length; for d >> f this is the pinhole k = p d / f)
#   field of view along the slot:  FOV = k * W   (W = image width in px along the slot)
# The phone preset is CALIBRATED from our recordings (k_ref at d_ref, scaled ~ d), because its
# nominal optics predict k about 2.3x smaller than measured. Video metadata rule out a lens change
# or digital zoom (main camera 5.96 mm, 26 mm equiv., full 3840x2160 frame) and the 15 cm distance was
# measured with a ruler. With the nominal k the pitch in px means a 0.09-0.11 mm wire and a 4.8-5.7 mm
# slot, i.e. d_D = 0.2 mm / L = 11.1 mm are probably wrong (to confirm on the spool label / caliper).
# ---------------------------------------------------------------------------------------------
SLOT_FOV_MARGIN = 1.2      # the field of view must cover the slot plus 20 %


@dataclass(frozen=True)
class VideoMode:
    label: str
    width_px: int          # along the slot
    height_px: int
    fps: float
    pixel_um: float        # effective pixel pitch on the sensor in this mode (after binning/scaling)


@dataclass(frozen=True)
class Lens:
    label: str
    focal_mm: float | None
    min_focus_mm: float | None = None
    k_ref_mm_per_px: float | None = None   # calibrated k at d_ref_mm for a 3840 px wide image
    d_ref_mm: float | None = None
    note: str = ""


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    sensor: str
    modes: tuple[VideoMode, ...]
    lenses: tuple[Lens, ...]
    source: str
    nominal: bool = True


CAMERAS: tuple[Camera, ...] = (
    Camera("iphone15", "iPhone 15 (our recordings)", "48 MP main, 1/1.56 in",
           (VideoMode("4K 60 fps", 3840, 2160, 60, 2.1), VideoMode("4K 30 fps", 3840, 2160, 30, 2.1),
            VideoMode("1080p 240 fps", 1920, 1080, 240, 4.2)),
           (Lens("1x main", 6.0, 150, 0.115, 150, "k_ref = mean of T06, T07 (0.114, 0.116 mm/px at 15 cm)"),
            Lens("2x crop", 12.0, 150, 0.0977, 150, "k_ref = T02 (0.0977 mm/px at 15 cm), crop of a 1x 4K clip (26 mm equiv.)")),
           "k calibrated on the lab recordings; nominal optics (f, pixel) from public specs, not verified", False),
    Camera("pi_hq", "Raspberry Pi HQ Camera", "Sony IMX477, 4056x3040, 1.55 um",
           (VideoMode("2028x1520 40 fps (2x2 binned)", 2028, 1520, 40, 3.1),
            VideoMode("2028x1080 50 fps (2x2 binned)", 2028, 1080, 50, 3.1),
            VideoMode("1332x990 120 fps (binned, cropped)", 1332, 990, 120, 3.1)),
           (Lens("16 mm C-mount", 16.0, 200, note="closer than ~20 cm needs an extension tube"),
            Lens("25 mm C-mount", 25.0, 200, note="closer than ~20 cm needs an extension tube")),
           "nominal datasheet values (Raspberry Pi HQ Camera product brief)"),
    Camera("pi_cam3", "Raspberry Pi Camera Module 3", "Sony IMX708, 4608x2592, 1.4 um",
           (VideoMode("2304x1296 56 fps (2x2 binned)", 2304, 1296, 56, 2.8),
            VideoMode("1536x864 120 fps (binned, cropped)", 1536, 864, 120, 2.8),
            VideoMode("4608x2592 14 fps (full)", 4608, 2592, 14, 1.4)),
           (Lens("4.74 mm fixed (autofocus)", 4.74, 100),),
           "nominal datasheet values (Raspberry Pi Camera Module 3 product brief)"),
    Camera("mv5mp", "5 MP machine-vision camera", "Sony IMX264 class, 2448x2048, 3.45 um",
           (VideoMode("2448x2048 35 fps (USB3)", 2448, 2048, 35, 3.45),
            VideoMode("2448x1024 70 fps (ROI)", 2448, 1024, 70, 3.45)),
           (Lens("25 mm C-mount", 25.0, 100, note="with a 5-10 mm extension ring for close focus"),
            Lens("35 mm C-mount", 35.0, 150)),
           "nominal values of a typical USB3 IMX264 camera; check the actual model's datasheet"),
)


def camera_by_id(cam_id: str) -> Camera:
    for c in CAMERAS:
        if c.id == cam_id:
            return c
    raise KeyError(cam_id)


def k_thin_lens(pixel_um: float, focal_mm: float, distance_mm: float) -> float:
    """k = p (d - f) / f  [mm/px];  -> pinhole p d / f for d >> f."""
    if distance_mm <= focal_mm:
        raise ValueError("object distance must be larger than the focal length")
    return pixel_um * 1e-3 * (distance_mm - focal_mm) / focal_mm


def k_for(cam: Camera, mode: VideoMode, lens: Lens, distance_mm: float) -> tuple[float, str]:
    """Pixel scale for a camera/mode/lens at a distance; calibrated if the lens has k_ref."""
    if lens.k_ref_mm_per_px is not None:
        return lens.k_ref_mm_per_px * (distance_mm / lens.d_ref_mm) * (3840 / mode.width_px), "calibrated"
    return k_thin_lens(mode.pixel_um, lens.focal_mm, distance_mm), "nominal (thin lens)"


def plan_setup(cam_id: str, mode_i: int, lens_i: int, distance_mm: float, d_wire_mm: float = 0.2,
               rpm: float = 300, slot_mm: float = 11.1, sigma_c_px: float = 0.5,
               min_px_track: float = 2.0, min_px_gap: float = N_D_MIN, min_frames_rev: float = 3.0) -> dict:
    """Everything the planner shows for one setup. k -> eq. (48)-(67) via evaluate()."""
    cam = camera_by_id(cam_id)
    mode, lens = cam.modes[mode_i], cam.lenses[lens_i]
    k, how = k_for(cam, mode, lens, distance_mm)
    fov = k * mode.width_px
    ev = evaluate(Inputs("plan", L_mm=fov, P_px=mode.width_px, d_wire_mm=d_wire_mm,
                         sigma_c_px=sigma_c_px, fps=mode.fps, rpm=rpm, frames_per_rev_req=min_frames_rev))
    n_d = ev["N_D_px_per_wire (52)"]
    fpr = ev["N_frame_per_rev (62)"]
    return {
        "k_mm_per_px": k, "k_source": how,
        "k_nominal_mm_per_px": k_thin_lens(mode.pixel_um, lens.focal_mm, distance_mm) if lens.focal_mm else None,
        "fov_mm": fov, "fov_h_mm": k * mode.height_px,
        "slot_fits": fov >= SLOT_FOV_MARGIN * slot_mm, "slot_px": slot_mm / k,
        "N_D_px_per_wire": n_d, "sigma_S_mm": ev["sigma_S_mm (56)"], "G_max_min_mm": ev["G_max_min_mm (60)"],
        "frames_per_rev": fpr, "n_max_rpm": ev[f"n_max_rpm, {min_frames_rev:g} frames/rev (66)"],
        "tracker_ok": n_d >= min_px_track, "gap_ok": n_d >= min_px_gap, "speed_ok": fpr >= min_frames_rev,
        "focus_ok": lens.min_focus_mm is None or distance_mm >= lens.min_focus_mm,
        "distance_for_gap_mm": distance_for_k(cam, mode, lens, d_wire_mm / min_px_gap),
    }


def distance_for_k(cam: Camera, mode: VideoMode, lens: Lens, k_target: float) -> float:
    """Inverse of k_for: the distance that gives k_target."""
    if lens.k_ref_mm_per_px is not None:
        return k_target / (lens.k_ref_mm_per_px * (3840 / mode.width_px)) * lens.d_ref_mm
    return lens.focal_mm * (1 + k_target / (mode.pixel_um * 1e-3))


# Measured on T02_15cm_003 (see docs/thesis_equation_map.md for the origin of each value):
#   P = slot width 113.7 px (wire_tracker.py), L = 55.5 turns/layer x 0.2 mm = 11.1 mm (ASSUMED: tight layer),
#   sigma_c = 0.13 px  (std of the wire x while the wire stands still, 0.5-6.5 s),
#   rpm = 10.9 px/s traverse / 2.05 px per turn * 60 = 318 rpm.
MEASURED = Inputs("measured T02_15cm_003", L_mm=11.1, P_px=113.7, d_wire_mm=0.20, sigma_c_px=0.13,
                  fps=59.94, rpm=318)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L-mm", type=float)
    ap.add_argument("--P-px", type=float)
    ap.add_argument("--d-wire", type=float)
    ap.add_argument("--sigma-c", type=float)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--rpm", type=float)
    ap.add_argument("--output", type=Path, default=Path("outputs/tables/system_params.csv"))
    a = ap.parse_args()

    measured = MEASURED
    overrides = {"L_mm": a.L_mm, "P_px": a.P_px, "d_wire_mm": a.d_wire, "sigma_c_px": a.sigma_c,
                 "fps": a.fps, "rpm": a.rpm}
    if any(v is not None for v in overrides.values()):
        d = asdict(MEASURED)
        d.update({k: v for k, v in overrides.items() if v is not None})
        d["name"] = "measured (CLI)"
        measured = Inputs(**d)

    scen = [THESIS, THESIS_049, measured]
    table = pd.DataFrame({s.name: evaluate(s) for s in scen})
    inputs = pd.DataFrame({s.name: asdict(s) for s in scen}).drop(index="name")
    out = pd.concat([inputs, table])

    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else v
    print(out.map(fmt).to_string())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, encoding="utf-8-sig")
    sweep = k_sweep()
    print("\nk selection (thesis 8.1.1):")
    print(sweep.map(fmt).to_string(index=False))
    sweep.to_csv(a.output.with_name("k_selection.csv"), index=False, encoding="utf-8-sig")
    print(f"\nSaved: {a.output}, {a.output.with_name('k_selection.csv')}")


if __name__ == "__main__":
    main()
