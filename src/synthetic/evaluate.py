"""Evaluate the methods on synthetic data with known ground truth.

1. tracker sweep  - wire_tracker.py on rendered videos for a grid of pixel scales k,
                    blur and glare; error of the wire position vs truth and detection of a stall.
2. profile sweep  - gap_detection.py (thesis method) on rendered silhouettes for a grid of
                    pixels-per-wire; error of G_i and detection rate of a known gap.

Results go to outputs/synthetic/ (CSV + figures). These answer the setup question
"what camera configuration is needed" with numbers instead of a single recording.

Usage:
    python -m src.synthetic.evaluate --quick       # small grid, ~2 min
    python -m src.synthetic.evaluate               # full grid
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.synthetic.winding_sim import SimConfig, write_outputs, render_profile
from src.tracking.wire_tracker import track_video, TrackerParams
from src.vision import gap_detection as gd


# ------------------------------------------------------------------ tracker vs truth

def compare_track(track: pd.DataFrame, events: pd.DataFrame, sim_dir: Path) -> dict:
    meta = json.loads((sim_dir / "sim_meta.json").read_text())
    cfg, lay = meta["config"], meta["layout"]
    k = cfg["k_mm_per_px"]
    gt = pd.read_csv(sim_dir / "ground_truth.csv")
    n = min(len(gt), len(track))
    gt, tr = gt.iloc[:n], track.iloc[:n]
    y0, y1 = meta["tracker"]["band_y"]
    y_ref = (y0 + y1) / 2
    # (a) localisation where the tracker measures: true wire line evaluated at the band centre row
    frac = (y_ref - lay["coil_bot"]) / (lay["tip_y"] - lay["coil_bot"])
    gt_ref = gt.x_wire_px + (gt.x_guide_px - gt.x_wire_px) * frac
    err_mm = (tr.wire_x - gt_ref) * k
    # (b) laid position: tracker line extrapolated to the coil contact row (adds tilt noise x lever arm)
    x_contact_est = tr.wire_x + tr.wire_tilt_px_per_row * (lay["coil_bot"] - y_ref)
    err_contact_mm = (x_contact_est - gt.x_wire_px) * k
    active = (gt.layer >= 0) & (gt.defect == 0)
    stall_true = [(t0, t0 + d) for t0, d in cfg["stalls"]]
    hit, fp = 0, 0
    for _, e in events.iterrows():
        if any(e.t_start_s <= b + 0.5 and e.t_end_s >= a - 0.5 for a, b in stall_true):
            hit += 1
        else:
            fp += 1
    detected = sum(any(e.t_start_s <= b + 0.5 and e.t_end_s >= a - 0.5 for _, e in events.iterrows())
                   for a, b in stall_true)
    return {"k_mm_per_px": k, "px_per_wire": cfg["d_wire_mm"] / k, "blur_px": cfg["blur_px"],
            "glare": cfg["glare"], "noise": cfg["noise"],
            "tracked_frac": float(tr.wire_x.notna().mean()),
            "pos_rmse_mm": float(np.sqrt(np.nanmean(err_mm[active] ** 2))),
            "pos_p95_mm": float(np.nanpercentile(np.abs(err_mm[active]), 95)),
            "contact_rmse_mm": float(np.sqrt(np.nanmean(err_contact_mm[active] ** 2))),
            "stalls_true": len(stall_true), "stalls_detected": detected, "false_events": fp}


def tracker_sweep(ks, blurs, glares, out: Path, seed: int = 0) -> pd.DataFrame:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for k in ks:
            for b in blurs:
                for g in glares:
                    cfg = SimConfig(k_mm_per_px=k, blur_px=b, glare=g, noise=3.0, turns_per_layer=30,
                                    layers=2, stalls=[(6.0, 1.2)], seed=seed)
                    d = Path(td) / f"k{k}_b{b}_g{g}"
                    meta = write_outputs(cfg, d)
                    geo = meta["tracker"]
                    try:
                        res = track_video(d / "video.mp4", d.name, tuple(geo["band_y"]),
                                          tuple(geo["nozzle_band_y"]), None, TrackerParams.from_mm(k),
                                          tables_dir=None, figures_dir=None, verbose=False)
                        row = compare_track(res["track"], res["events"], d)
                    except Exception as ex:  # tracker cannot find the slot etc.
                        row = {"k_mm_per_px": k, "px_per_wire": 0.2 / k, "blur_px": b, "glare": g,
                               "noise": 3.0, "tracked_frac": 0.0, "pos_rmse_mm": np.nan, "pos_p95_mm": np.nan,
                               "stalls_true": 1, "stalls_detected": 0, "false_events": 0, "error": str(ex)}
                    rows.append(row)
                    print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tracker_sweep.csv", index=False)
    return df


# ------------------------------------------------------------------ thesis gap method vs truth

def profile_sweep(px_per_wire, gap_mm_list, out: Path, reps: int = 8, noise: float = 6.0, blur: float = 0.6,
                  glare: float = 0.0, d_wire: float = 0.2) -> pd.DataFrame:
    rows = []
    for d_px in px_per_wire:
        k = d_wire / d_px
        for gap_mm in gap_mm_list:
            gap_px = gap_mm / k
            for rep in range(reps):
                xs = [d_px + i * d_px for i in range(5)]
                xs += [xs[-1] + d_px + gap_px + i * d_px for i in range(5)]
                img = render_profile(np.array(xs), d_px, height=int(4 * d_px + 6), y_c=2 * d_px + 2,
                                     noise=noise, blur=blur, glare=glare, seed=rep)
                r = gd.run(img, gd.Params(k=k, d_wire=d_wire, g_max=0.042, median_k=3))
                g = r.gaps
                true_x = 0.5 * (xs[4] + xs[5])
                if g is None or g.empty:
                    rows.append({"px_per_wire": d_px, "k": k, "gap_true_mm": gap_mm, "rep": rep,
                                 "n_centres": len(r.centres), "gap_meas_mm": np.nan, "detected": 0,
                                 "false_defects": 0, "normal_G_std_mm": np.nan})
                    continue
                mid = 0.5 * (g.x_c_i + g.x_c_i1)
                i = (mid - true_x).abs().idxmin()
                located = abs(mid[i] - true_x) < d_px / 2
                others = g.drop(index=i)
                rows.append({"px_per_wire": d_px, "k": k, "gap_true_mm": gap_mm, "rep": rep,
                             "n_centres": len(r.centres),
                             "gap_meas_mm": float(g.G_mm[i]) if located else np.nan,
                             "detected": int(located and g.D[i] == 1),
                             "false_defects": int(others.D.sum()),
                             "normal_G_std_mm": float(others.G_mm.std()) if len(others) > 1 else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "profile_sweep_raw.csv", index=False)
    summ = (df.groupby(["px_per_wire", "gap_true_mm"])
              .agg(k=("k", "first"), centres=("n_centres", "mean"), gap_meas_mean=("gap_meas_mm", "mean"),
                   gap_meas_std=("gap_meas_mm", "std"), detect_rate=("detected", "mean"),
                   false_defects=("false_defects", "mean"), normal_G_std=("normal_G_std_mm", "mean"))
              .reset_index())
    summ["bias_mm"] = summ.gap_meas_mean - summ.gap_true_mm
    summ.to_csv(out / "profile_sweep.csv", index=False)
    return summ


def plot_results(tr: pd.DataFrame | None, pr: pd.DataFrame | None, out: Path) -> None:
    if tr is not None and not tr.empty:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for (b, g), sub in tr.groupby(["blur_px", "glare"]):
            sub = sub.sort_values("px_per_wire")
            ax[0].plot(sub.px_per_wire, sub.pos_rmse_mm * 1000, "o-", label=f"blur {b}, glare {g}")
            ax[1].plot(sub.px_per_wire, sub.stalls_detected - 0.02 * sub.false_events, "o-", label=f"blur {b}, glare {g}")
        ax[0].set_xlabel("pixels per wire diameter (d_D / k)")
        ax[0].set_ylabel("wire position RMSE, µm")
        ax[0].set_xscale("log")
        ax[0].axhline(14, ls="--", color="0.5", lw=1)
        ax[0].text(ax[0].get_xlim()[0], 15, " thesis σ_S = 14 µm", fontsize=8, color="0.4")
        ax[1].set_xlabel("pixels per wire diameter")
        ax[1].set_ylabel("stall detected (1 = yes)")
        ax[1].set_xscale("log")
        for a in ax:
            a.grid(alpha=0.3)
        ax[0].legend(fontsize=7)
        ax[0].set_title("Wire tracker vs ground truth")
        fig.tight_layout()
        fig.savefig(out / "tracker_sweep.png", dpi=130)
        plt.close(fig)
    if pr is not None and not pr.empty:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for d_px, sub in pr.groupby("px_per_wire"):
            ax[0].plot(sub.gap_true_mm, sub.gap_meas_mean, "o-", label=f"{d_px:g} px/wire")
            ax[1].plot(sub.gap_true_mm, sub.detect_rate, "o-", label=f"{d_px:g} px/wire")
        lim = pr.gap_true_mm.max()
        ax[0].plot([0, lim], [0, lim], "k--", lw=1)
        ax[0].set_xlabel("true gap G, mm")
        ax[0].set_ylabel("measured G, mm")
        ax[1].axvline(0.042, color="0.5", ls="--", lw=1)
        ax[1].set_xlabel("true gap G, mm")
        ax[1].set_ylabel("detection rate (G > G_max = 0.042 mm)")
        for a in ax:
            a.grid(alpha=0.3)
            a.legend(fontsize=7)
        ax[0].set_title("Thesis gap method (eq. 44-46) vs ground truth")
        fig.tight_layout()
        fig.savefig(out / "profile_sweep.png", dpi=130)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("outputs/synthetic"))
    ap.add_argument("--skip-tracker", action="store_true")
    ap.add_argument("--skip-profile", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.quick:
        ks, blurs, glares = [0.1, 0.05, 0.02], [0.8], [0.6]
        pxw, gaps, reps = [2, 5, 10], [0.0, 0.04, 0.08], 4
    else:
        ks, blurs, glares = [0.1, 0.07, 0.05, 0.035, 0.02], [0.8, 2.0], [0.0, 0.8]
        pxw, gaps, reps = [2, 4, 6, 8, 10, 14, 20], [0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.2], 8
    tr = None if a.skip_tracker else tracker_sweep(ks, blurs, glares, a.out)
    pr = None if a.skip_profile else profile_sweep(pxw, gaps, a.out, reps=reps)
    if pr is not None:
        print(pr.round(4).to_string(index=False))
    plot_results(tr, pr, a.out)
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
