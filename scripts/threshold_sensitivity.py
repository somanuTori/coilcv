"""Sensitivity of the channel-A event rules to the thresholds (THRESHOLDS_MM, speed tolerance, minimum
defect duration).

The thresholds in src/tracking/wire_tracker.py were chosen on T02_15cm_003, not tuned. This script checks
how much the findings depend on them. It re-applies the same flag / event / class functions of the
tracker to the saved tracks, so the videos are not processed again:

  1. lab      - results/experiments/<id>/track_simplified_<id>.csv for the three analysed recordings;
                one threshold is varied at a time, then a lag x linear grid. For each setting: number of
                displacement defects, whether the systematic defect near position 0.86 is found, the other
                defects (time@position).
  2. noise    - the noise floor of |dlambda| (lag) and of the deviation from the straight traverse (linear)
                in winding layers outside events, to compare with the thresholds.
  3. synthetic - rendered videos with a known stall (src/synthetic), tracked once; the lag x linear grid
                is re-applied: stall found or not, false defects.

Results go to results/sensitivity/ (CSV + summary.md).

Usage:
    python scripts/threshold_sensitivity.py                  # lab + synthetic (~2 min)
    python scripts/threshold_sensitivity.py --skip-synthetic # lab only; keeps the last synthetic CSV
"""
from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking import wire_tracker as wt  # noqa: E402

EXP = ROOT / "results" / "experiments"
VIDEOS = ["T02_15cm_003", "T06_15cm_001", "T07_15cm_001"]
DEFAULTS = dict(jump=wt.THRESHOLDS_MM["jump"], resid=wt.THRESHOLDS_MM["resid"],
                linear=wt.THRESHOLDS_MM["linear"], lag=wt.THRESHOLDS_MM["lag"],
                speed_tol=wt.TrackerParams.speed_tol, min_def=0.3)
GRID = {"lag": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5],
        "linear": [0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8],
        "jump": [0.3, 0.4, 0.6, 0.8, 1.2],
        "resid": [0.2, 0.3, 0.4, 0.6, 0.8],
        "speed_tol": [0.3, 0.4, 0.5, 0.7, 1.0],
        "min_def": [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]}
JOINT_LAG = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5]
JOINT_LINEAR = [0.1, 0.15, 0.2, 0.3, 0.4]
SYSTEMATIC = (0.80, 0.95)      # position window of the systematic defect (thesis sec. 4.5: ~0.86)


def load_lab(vid: str) -> dict:
    d = EXP / vid
    s = pd.read_csv(d / f"track_simplified_{vid}.csv")
    sp = pd.read_csv(d / f"system_params_{vid}.csv", index_col=0)["value"]
    k = float(sp["k_mm_per_px (48)"])
    fps = 1 / float(np.median(np.diff(s.time_s)))
    df = s.rename(columns={"wire_x_px": "wire_x", "nozzle_x_px": "nozzle_x"})
    # lag_px = wire_x + tilt * (band_top - y_ref) - nozzle_x  ->  recover the lever (band_top - y_ref)
    m = df.wire_tilt_px_per_row.abs() > 1e-2
    lever = float(np.median((df.lag_px - df.wire_x + df.nozzle_x)[m] / df.wire_tilt_px_per_row[m]))
    keep = ["wire_x", "time_s", "wire_tilt_px_per_row", "frame", "nozzle_x", "wire_pos_norm", "layer"]
    return {"df": df[keep], "k": k, "fps": fps, "lever": lever}


def apply_rules(track: pd.DataFrame, k: float, fps: float, lever: float, jump: float, resid: float,
                linear: float, lag: float, speed_tol: float, min_def: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same chain as track_video(): flags -> events -> classes, thresholds in mm."""
    df = track.copy()
    p = wt.TrackerParams()
    df = wt.flag_anomalies(df, fps, jump / k, resid / k)
    df = wt.flag_traverse_irregularity(df, fps, p.min_layer_coverage, p.min_layer_s, linear / k, speed_tol)
    df = wt.flag_wire_vs_nozzle(df, lever, 0.0, lag / k)   # band_top - y_ref = lever
    ev = wt.anomaly_events(df, fps)
    if len(ev):
        ev["class"] = ev.apply(lambda e: wt.classify_event(e, min_def), axis=1)
    return df, ev


def describe(ev: pd.DataFrame) -> dict:
    dd = ev[ev["class"] == "displacement_defect"] if len(ev) else ev
    if not len(dd):
        return {"n_defects": 0, "systematic_found": False, "systematic_time_s": "", "other_defects": "",
                "n_minor": int((ev["class"] == "minor").sum()) if len(ev) else 0}
    sysd = dd[dd.pos_norm.between(*SYSTEMATIC)]
    other = dd.drop(sysd.index)
    return {"n_defects": len(dd), "systematic_found": len(sysd) > 0,
            "systematic_time_s": "; ".join(f"{a}-{b}" for a, b in zip(sysd.t_start_s, sysd.t_end_s)),
            "other_defects": "; ".join(f"{t}@{p}" for t, p in zip(other.t_start_s, other.pos_norm)),
            "n_minor": int((ev["class"] == "minor").sum())}


def lab_sweep(lab: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for name, values in GRID.items():
        for v in values:
            thr = {**DEFAULTS, name: v}
            for vid, L in lab.items():
                _, ev = apply_rules(L["df"], L["k"], L["fps"], L["lever"], **thr)
                rows.append({"param": name, "value": v, "default": v == DEFAULTS[name], "video": vid,
                             **describe(ev)})
    one = pd.DataFrame(rows)
    rows = []
    for lag, lin in itertools.product(JOINT_LAG, JOINT_LINEAR):
        res = {vid: describe(apply_rules(L["df"], L["k"], L["fps"], L["lever"],
                                         **{**DEFAULTS, "lag": lag, "linear": lin})[1]) for vid, L in lab.items()}
        rows.append({"lag_mm": lag, "linear_mm": lin,
                     "systematic_in_all": all(r["systematic_found"] for r in res.values()),
                     "other_defects": sum(len(r["other_defects"].split("; ")) if r["other_defects"] else 0
                                          for r in res.values()),
                     **{f"other_{vid}": r["other_defects"] for vid, r in res.items()}})
    return one, pd.DataFrame(rows)


def noise_floor(lab: dict) -> pd.DataFrame:
    """|dlambda| and |linear deviation| in winding layers, outside defect / turnaround events (+-0.5 s)."""
    rows = []
    for vid, L in lab.items():
        df, ev = apply_rules(L["df"], L["k"], L["fps"], L["lever"], **DEFAULTS)
        m = df.winding_layer.astype(bool)
        for _, e in ev[ev["class"].isin(["displacement_defect", "flange_turnaround"])].iterrows():
            m &= ~df.time_s.between(e.t_start_s - 0.5, e.t_end_s + 0.5)
        for col, name in [("lag_dev_px", "lag"), ("lin_resid_px", "linear")]:
            a = (df.loc[m, col].abs() * L["k"]).dropna()
            rows.append({"video": vid, "quantity": name, "threshold_mm": DEFAULTS[name],
                         "p95_mm": round(a.quantile(0.95), 3), "p99_mm": round(a.quantile(0.99), 3),
                         "max_mm": round(a.max(), 3)})
        dd = ev[ev["class"] == "displacement_defect"]
        sysd = dd[dd.pos_norm.between(*SYSTEMATIC)]
        for _, e in sysd.iterrows():
            rows.append({"video": vid, "quantity": "lag, systematic defect peak", "threshold_mm": DEFAULTS["lag"],
                         "max_mm": round(e.max_lag_dev_px * L["k"], 3)})
            rows.append({"video": vid, "quantity": "linear, systematic defect peak",
                         "threshold_mm": DEFAULTS["linear"], "max_mm": round(e.max_lin_resid_px * L["k"], 3)})
    return pd.DataFrame(rows)


def synthetic_sweep() -> pd.DataFrame:
    from src.synthetic.winding_sim import SimConfig, write_outputs
    cases = [(0.05, 0.8, 0.0, 0), (0.10, 0.8, 0.0, 0), (0.10, 2.0, 0.8, 1), (0.115, 2.0, 0.8, 2), (0.13, 2.0, 0.8, 3)]
    stall = (6.0, 7.2)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for k, blur, glare, seed in cases:
            cfg = SimConfig(k_mm_per_px=k, blur_px=blur, glare=glare, noise=3.0, turns_per_layer=30, layers=2,
                            stalls=[(stall[0], stall[1] - stall[0])], seed=seed)
            d = Path(td) / f"k{k}_s{seed}"
            geo = write_outputs(cfg, d)["tracker"]
            res = wt.track_video(d / "video.mp4", d.name, tuple(geo["band_y"]), tuple(geo["nozzle_band_y"]), None,
                                 wt.TrackerParams.from_mm(k), tables_dir=None, figures_dir=None, verbose=False)
            y0, y1 = geo["band_y"]
            track = res["track"][["wire_x", "time_s", "wire_tilt_px_per_row", "frame", "nozzle_x",
                                  "wire_pos_norm", "layer"]]
            for lag, lin in itertools.product(JOINT_LAG, JOINT_LINEAR):
                _, ev = apply_rules(track, k, res["fps"], y0 - (y0 + y1) / 2,
                                    **{**DEFAULTS, "lag": lag, "linear": lin})
                dd = ev[ev["class"] == "displacement_defect"] if len(ev) else ev
                near = [(e.t_start_s <= stall[1] + 0.5) and (e.t_end_s >= stall[0] - 0.5) for _, e in dd.iterrows()]
                rows.append({"k_mm_per_px": k, "blur_px": blur, "glare": glare, "seed": seed, "lag_mm": lag,
                             "linear_mm": lin, "stall_found": any(near), "false_defects": len(near) - sum(near)})
            print(f"  synthetic k={k} done", flush=True)
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional tabulate dependency."""
    cols = list(df.columns)
    fmt = lambda v: "" if pd.isna(v) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def summary_md(one: pd.DataFrame, joint: pd.DataFrame, noise: pd.DataFrame, syn: pd.DataFrame | None) -> str:
    out = ["# Threshold sensitivity (channel A)", "",
           f"Defaults: {', '.join(f'{k} {v}' for k, v in DEFAULTS.items())} (mm; speed_tol as a fraction; "
           "min_def in s). Systematic defect = displacement defect at position "
           f"{SYSTEMATIC[0]}-{SYSTEMATIC[1]}.", "",
           "## One threshold at a time (lab recordings)", ""]
    tagged = one.assign(other=[f"{v[:3]}: {o}" if o else "" for v, o in zip(one.video, one.other_defects)])
    g = (tagged.groupby(["param", "value"], sort=False)
            .agg(systematic_in=("systematic_found", "sum"), defects=("n_defects", "sum"),
                 other_defects=("other", lambda s: "; ".join(x for x in s if x)))
            .reset_index())
    out.append(md_table(g))
    out += ["", "## lag x linear (lab recordings)", "",
            md_table(joint[["lag_mm", "linear_mm", "systematic_in_all", "other_defects"]]),
            "", "## Noise floor in winding layers outside events vs thresholds", "",
            md_table(noise)]
    if syn is not None:
        p = (syn.groupby(["lag_mm", "linear_mm"])
                .agg(stall_found=("stall_found", "sum"), cases=("stall_found", "size"),
                     false_defects=("false_defects", "sum")).reset_index())
        out += ["", "## Synthetic videos with a known stall (5 cases, k = 0.05-0.13 mm/px)", "",
                md_table(p)]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sensitivity")
    ap.add_argument("--skip-synthetic", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lab = {vid: load_lab(vid) for vid in VIDEOS}
    one, joint = lab_sweep(lab)
    noise = noise_floor(lab)
    one.to_csv(a.out / "lab_one_at_a_time.csv", index=False)
    joint.to_csv(a.out / "lab_lag_linear.csv", index=False)
    noise.to_csv(a.out / "lab_noise_floor.csv", index=False)
    syn_csv = a.out / "synthetic_lag_linear.csv"
    syn = pd.read_csv(syn_csv) if syn_csv.exists() else None   # --skip-synthetic keeps the last run
    if not a.skip_synthetic:
        syn = synthetic_sweep()
        syn.to_csv(syn_csv, index=False)
    (a.out / "summary.md").write_text(summary_md(one, joint, noise, syn), encoding="utf-8")
    print(f"Saved to {a.out}")
    base = one[one.default].drop_duplicates("video")
    print(base[["video", "n_defects", "systematic_time_s", "other_defects"]].to_string(index=False))


if __name__ == "__main__":
    main()
