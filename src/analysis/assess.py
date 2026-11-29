"""Assess a coil-winding camera setup from the user's videos and setup table.

For every row of the setup table:
  1. video properties (resolution, fps, duration)
  2. pixel scale k from the detected slot width and the known slot width in mm
  3. wire tracking (src/tracking/wire_tracker.py) with thresholds in mm
  4. image quality around the coil: sharpness, glare, wire contrast
  5. system parameters of the thesis, eq. (48)-(67) (src/utils/system_params.py)
  6. process check against the log: spindle speed, layers, turns per layer
  7. wire displacement events (classified defect / artifact)
  8. whether the thesis gap method (eq. 44-47) is applicable, and why not
  9. recommendations: what to change in the setup to reach the targets
Then a cross-video summary (systematic defects = same layer and slot position in several videos).

Outputs: <out>/report.md, <out>/summary.csv, <out>/<video_id>/ tables and figures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.tracking.wire_tracker import (TrackerParams, find_slot_edges, track_video)
from src.analysis.process_check import process_metrics
from src.utils.system_params import Inputs, evaluate
from src.utils.video_io import open_video

# Targets (thesis section 8 and synthetic validation, docs/thesis_equation_map.md)
TARGET_PX_PER_WIRE_GAP = 10      # thesis (52)-(53); synthetic: 8 px gives false defects
MIN_PX_PER_WIRE_TRACK = 2        # synthetic: tracker RMSE <= 6 um at 2 px/wire
MIN_FRAMES_PER_REV = 3           # thesis (66)
MAX_CLIPPED_FRACTION = 0.01      # >1 % saturated pixels on the coil = glare problem
MIN_WIRE_SNR = 5.0
MAX_LOST_FRACTION = 0.05

SETUP_COLUMNS = ["video_file", "video_id", "camera", "resolution", "fps", "distance_cm", "zoom", "angle_deg",
                 "lighting", "background", "view", "wire_diameter_mm", "slot_width_mm", "spindle_rpm",
                 "turns_per_layer", "layers", "band_y", "band_x", "nozzle_band_y", "notes"]


def _num(v, default=None):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _pair(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
        return None
    parts = str(v).replace(",", " ").split()
    return (int(float(parts[0])), int(float(parts[1]))) if len(parts) == 2 else None


def video_info(path: Path) -> dict:
    cap = open_video(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": fps, "frames": n, "duration_s": n / fps if fps else float("nan")}
    cap.release()
    return info


def sample_frames(path: Path, n: int = 40, band_x=None) -> list[np.ndarray]:
    cap = open_video(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for i in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(f[:, band_x[0]:band_x[1]] if band_x else f)
    cap.release()
    return out


def quick_slot(frames: list[np.ndarray], band_y) -> tuple[float, float]:
    band = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[band_y[0]:band_y[1]] for f in frames]).astype(np.float32)
    return find_slot_edges(np.median(band, axis=0))


def image_quality(frames: list[np.ndarray], band_y, slot) -> dict:
    """Quality of the coil image just above the wire band (the area a gap method would use)."""
    h = band_y[1] - band_y[0]
    y0 = max(0, band_y[0] - 4 * h)
    x0, x1 = int(slot[0]), int(math.ceil(slot[1]))
    lap, clip, contrast = [], [], []
    for f in frames[len(frames) // 2:]:                       # second half: coil is wound
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y0:band_y[0], x0:x1]
        if g.size == 0:
            continue
        lap.append(cv2.Laplacian(g, cv2.CV_64F).var())
        clip.append(float((g >= 250).mean()))
        contrast.append(float(g.std()))
    return {"sharpness_lapvar": float(np.median(lap)) if lap else float("nan"),
            "clipped_fraction": float(np.median(clip)) if clip else float("nan"),
            "coil_contrast_std": float(np.median(contrast)) if contrast else float("nan")}


def recommendations(row: dict) -> list[str]:
    rec = []
    nd = row["px_per_wire"]
    if nd < TARGET_PX_PER_WIRE_GAP:
        m = TARGET_PX_PER_WIRE_GAP / nd
        r = (f"Increase magnification x{m:.1f} (k {row['k_mm_per_px']:.3f} -> "
             f"{row['wire_diameter_mm'] / TARGET_PX_PER_WIRE_GAP:.3f} mm/px, slot should span "
             f"~{row['slot_width_mm'] / (row['wire_diameter_mm'] / TARGET_PX_PER_WIRE_GAP):.0f} px) "
             f"to measure gaps between turns (needs >= {TARGET_PX_PER_WIRE_GAP} px per wire).")
        if row.get("distance_cm"):
            r += (f" With the same lens: distance ~{row['distance_cm'] / m:.1f} cm instead of "
                  f"{row['distance_cm']:g} cm (check the minimum focus distance), or a {m:.0f}x tele/macro lens.")
        rec.append(r)
    if nd < MIN_PX_PER_WIRE_TRACK:
        rec.append(f"Wire is {nd:.1f} px wide - below the range validated on synthetic data for the tracker "
                   f"(>= {MIN_PX_PER_WIRE_TRACK} px); check the track plot, or magnify at least "
                   f"x{MIN_PX_PER_WIRE_TRACK / nd:.1f}.")
    if row.get("frames_per_rev") and row["frames_per_rev"] < MIN_FRAMES_PER_REV:
        rec.append(f"Only {row['frames_per_rev']:.1f} frames per revolution: raise fps or limit speed to "
                   f"{row['n_max_rpm_3fpr']:.0f} rpm (thesis eq. 66).")
    if str(row.get("view", "front")).lower() != "profile":
        rec.append("Front view: gaps can only be inferred from wire motion. For direct gap measurement "
                   "(thesis eq. 44-47) add a profile view - camera tangent to the layer edge, matte background "
                   "plate behind the coil, light at ~90 deg to the camera (thesis scheme 6).")
    if row.get("clipped_fraction", 0) > MAX_CLIPPED_FRACTION:
        rec.append(f"{row['clipped_fraction'] * 100:.1f}% of coil pixels are saturated: add crossed polarisers "
                   "or diffuse side light; lock exposure lower.")
    if row.get("wire_snr", 99) < MIN_WIRE_SNR:
        rec.append("Low wire contrast in the free span: use a dark matte background behind the wire.")
    if row.get("lost_fraction", 0) > MAX_LOST_FRACTION:
        rec.append(f"Wire lost in {row['lost_fraction'] * 100:.0f}% of frames: check band_y/band_x (ROI).")
    if row.get("defects", 0) > 0:
        rec.append(f"{row['defects']} wire displacement defect(s) detected - see events table; "
                   "if repeated at the same place in other runs the cause is systematic (process, not camera).")
    if not rec:
        rec.append("Setup meets all targets.")
    return rec


def still_jitter(x: pd.Series, fps: float, max_range_px: float = 1.0, default: float = 0.5) -> float:
    """sigma_c: std of the wire position while the wire stands still (parked guide).

    Still = the position stays within max_range_px over a centred 1 s window (a net-range test, so a
    slow traverse of ~0.1 px/frame is not mistaken for standing still). Each contiguous still run is
    centred on its own mean before pooling, so different parking positions do not count as jitter.
    """
    w = x.rolling(int(fps), center=True)
    still = ((w.max() - w.min()) < max_range_px).to_numpy()
    run_id = np.cumsum(np.r_[True, still[1:] != still[:-1]])
    var, n = 0.0, 0
    for r in np.unique(run_id[still]):
        seg = x[(run_id == r) & still].dropna()
        if len(seg) >= fps:
            var += float(((seg - seg.mean()) ** 2).sum())
            n += len(seg) - 1
    return float(np.sqrt(var / n)) if n > 0 else default


@dataclass
class AssessResult:
    summary: dict
    process: pd.DataFrame
    events: pd.DataFrame
    params: pd.Series


def assess_video(row: pd.Series, videos_dir: Path, out_dir: Path, verbose: bool = True) -> AssessResult:
    vid = str(row.get("video_id") or Path(str(row["video_file"])).stem)
    path = videos_dir / str(row["video_file"])
    info = video_info(path)
    fps = _num(row.get("fps")) or info["fps"]
    band_y, band_x, nozzle = _pair(row.get("band_y")), _pair(row.get("band_x")), _pair(row.get("nozzle_band_y"))
    if band_y is None:
        raise ValueError(f"{vid}: band_y is empty - run `python coilcv.py roi --video {path}` to set the ROI.")
    d_wire = _num(row.get("wire_diameter_mm"), 0.2)
    rpm = _num(row.get("spindle_rpm"))
    tpl = _num(row.get("turns_per_layer"))
    slot_mm = _num(row.get("slot_width_mm")) or (tpl * d_wire if tpl else None)
    if not slot_mm:
        raise ValueError(f"{vid}: give slot_width_mm or turns_per_layer (to compute the pixel scale k).")

    frames = sample_frames(path, 40, band_x)
    slot = quick_slot(frames, band_y)
    slot_px = slot[1] - slot[0]
    k = slot_mm / slot_px                                         # thesis (48): k = L / P
    vdir = out_dir / vid
    vdir.mkdir(parents=True, exist_ok=True)
    # a winding layer must last >= 60 % of its expected duration (turns per layer / revolutions per s)
    min_layer_s = 0.6 * tpl / (rpm / 60) if (tpl and rpm) else 6.0
    res = track_video(path, vid, band_y, nozzle, band_x, TrackerParams.from_mm(k, min_layer_s=min_layer_s),
                      tables_dir=vdir, figures_dir=vdir, verbose=False)
    tr, ev = res["track"], res["events"]
    q = image_quality(frames, band_y, slot)

    sigma_c = still_jitter(tr.wire_x, fps)
    p = pd.Series(evaluate(Inputs(vid, L_mm=slot_mm, P_px=slot_px, d_wire_mm=d_wire, sigma_c_px=sigma_c, fps=fps,
                        rpm=rpm or 300)))
    proc = process_metrics(tr, fps, res["slot"][1] - res["slot"][0], d_wire, rpm, tpl, _num(row.get("layers")),
                           slot_mm)
    defects = ev[ev["class"] == "displacement_defect"] if not ev.empty else ev
    summary = {
        "video_id": vid, "file": str(row["video_file"]), "resolution": f"{info['width']}x{info['height']}",
        "fps": round(fps, 2), "duration_s": round(info["duration_s"], 1),
        "view": row.get("view") or "front", "distance_cm": _num(row.get("distance_cm")),
        "wire_diameter_mm": d_wire, "slot_width_mm": slot_mm, "slot_px": round(slot_px, 1),
        "k_mm_per_px": k, "px_per_wire": d_wire / k,
        "frames_per_rev": p["N_frame_per_rev (62)"] if rpm else None,
        "n_max_rpm_3fpr": p[[c for c in p.index if c.startswith("n_max_rpm, 3")][0]],
        "sigma_c_px": sigma_c, "sigma_S_mm": p["sigma_S_mm (56)"], "G_max_min_mm": p["G_max_min_mm (60)"],
        "tracked_fraction": float(tr.wire_x.notna().mean()), "lost_fraction": float(tr.wire_x.isna().mean()),
        "wire_snr": float(tr.snr.median()),
        **q,
        "winding_layers": int(tr.loc[tr.winding_layer, "layer"].nunique()),
        "rpm_log": rpm, "rpm_video": float(proc.loc[proc.quantity == "spindle speed, rpm", "video"].iloc[0]),
        "defects": int(len(defects)),
        "flange_events": int((ev["class"] == "flange_turnaround").sum()) if not ev.empty else 0,
        "defect_positions": "; ".join(f"t={e.t_start_s:.1f}-{e.t_end_s:.1f}s pos={e.pos_norm:.2f} "
                                      f"lag={e.max_lag_dev_px:.0f}px" for _, e in defects.iterrows()),
        "gap_method": ("applicable" if str(row.get("view", "")).lower() == "profile"
                       and d_wire / k >= TARGET_PX_PER_WIRE_GAP else
                       f"not applicable ({'front view' if str(row.get('view', 'front')).lower() != 'profile' else ''}"
                       f"{', ' if str(row.get('view', 'front')).lower() != 'profile' and d_wire / k < TARGET_PX_PER_WIRE_GAP else ''}"
                       f"{f'{d_wire / k:.1f} px/wire < {TARGET_PX_PER_WIRE_GAP}' if d_wire / k < TARGET_PX_PER_WIRE_GAP else ''})"),
    }
    # winding-layer index of each defect (1 = first winding layer) for cross-video comparison
    wl = sorted(tr.loc[tr.winding_layer, "layer"].unique())
    if not defects.empty:
        defects = defects.assign(winding_layer_no=[wl.index(L) + 1 if L in wl else None for L in defects.layer])
    summary["recommendations"] = recommendations(summary)
    proc.to_csv(vdir / f"process_check_{vid}.csv", index=False, encoding="utf-8-sig")
    p.to_csv(vdir / f"system_params_{vid}.csv", header=["value"], encoding="utf-8-sig")
    if verbose:
        print(f"[{vid}] k={k:.4f} mm/px, {d_wire / k:.1f} px/wire, tracked {summary['tracked_fraction']:.0%}, "
              f"rpm {summary['rpm_video']:.0f} (log {rpm}), defects {summary['defects']}")
    return AssessResult(summary, proc, defects.assign(video_id=vid) if not defects.empty else defects, p)


def systematic_defects(results: list[AssessResult], pos_tol: float = 0.05) -> pd.DataFrame:
    ev = pd.concat([r.events for r in results if not r.events.empty], ignore_index=True) \
        if any(not r.events.empty for r in results) else pd.DataFrame()
    if ev.empty:
        return ev
    rows = []
    for (wl,), g in ev.groupby(["winding_layer_no"]):
        g = g.sort_values("pos_norm")
        cluster = [g.iloc[0]]
        for _, e in list(g.iterrows())[1:]:
            if abs(e.pos_norm - cluster[-1].pos_norm) <= pos_tol:
                cluster.append(e)
            else:
                rows.append(cluster)
                cluster = [e]
        rows.append(cluster)
    out = []
    for c in rows:
        vids = sorted({e.video_id for e in c})
        out.append({"winding_layer_no": int(c[0].winding_layer_no),
                    "pos_norm_mean": round(float(np.mean([e.pos_norm for e in c])), 3),
                    "videos": ", ".join(vids), "n_videos": len(vids),
                    "systematic": len(vids) >= 2})
    return pd.DataFrame(out).sort_values("n_videos", ascending=False)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    fmt = lambda v: "-" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def write_report(results: list[AssessResult], sysdef: pd.DataFrame, out_dir: Path) -> Path:
    S = pd.DataFrame([r.summary for r in results])
    S.drop(columns=["recommendations"]).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    L = ["# Coil winding camera setup assessment", ""]
    L += ["## Summary", "",
          "| video | resolution | fps | k, mm/px | px per wire | frames/rev | wire tracked | rpm video / log | defects | gap method |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, s in S.iterrows():
        fpr = f"{s.frames_per_rev:.1f}" if pd.notna(s.frames_per_rev) else "-"
        L.append(f"| {s.video_id} | {s.resolution} | {s.fps:g} | {s.k_mm_per_px:.4f} | {s.px_per_wire:.1f} | {fpr} | "
                 f"{s.tracked_fraction:.0%} | {s.rpm_video:.0f} / {s.rpm_log if pd.notna(s.rpm_log) else '-'} | "
                 f"{s.defects} | {s.gap_method} |")
    L += ["", f"Targets: >= {TARGET_PX_PER_WIRE_GAP} px per wire for gap measurement (thesis eq. 52-53, confirmed on "
          f"synthetic data), >= {MIN_PX_PER_WIRE_TRACK} px per wire for wire tracking, >= {MIN_FRAMES_PER_REV} frames "
          "per revolution (eq. 66).", ""]
    if not sysdef.empty:
        L += ["## Wire displacement defects across videos", "",
              "| winding layer | position in slot (0 = left flange, 1 = right) | videos | systematic |", "|---|---|---|---|"]
        for _, d in sysdef.iterrows():
            L.append(f"| {d.winding_layer_no} | {d.pos_norm_mean:.2f} | {d.videos} | {'yes' if d.systematic else 'no'} |")
        L.append("")
    for r in results:
        s = r.summary
        L += [f"## {s['video_id']}", "",
              f"![track]({s['video_id']}/wire_track_{s['video_id']}.png)", "",
              "| quantity | value |", "|---|---|",
              f"| pixel scale k | {s['k_mm_per_px']:.4f} mm/px (slot {s['slot_width_mm']:g} mm = {s['slot_px']} px) |",
              f"| pixels per wire N_D | {s['px_per_wire']:.1f} |",
              f"| centre jitter sigma_c | {s['sigma_c_px']:.2f} px -> sigma_S = {s['sigma_S_mm'] * 1000:.0f} um, "
              f"min detectable gap {s['G_max_min_mm'] * 1000:.0f} um |",
              f"| sharpness (Laplacian var.) | {s['sharpness_lapvar']:.0f} |",
              f"| saturated coil pixels | {s['clipped_fraction'] * 100:.2f} % |",
              f"| wire SNR | {s['wire_snr']:.1f} |",
              f"| winding layers | {s['winding_layers']} |",
              f"| defects | {s['defects']} {('- ' + s['defect_positions']) if s['defects'] else ''} |",
              f"| flange turnaround events (not counted) | {s['flange_events']} |", "",
              "Process check against the log:", "",
              md_table(r.process.round(3)), "",
              "**Recommendations**", ""] + [f"- {x}" for x in s["recommendations"]] + [""]
    path = out_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def assess(setup_csv: Path, videos_dir: Path, out_dir: Path, only: list[str] | None = None) -> Path:
    setup = pd.read_csv(setup_csv, dtype=str, keep_default_na=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for _, row in setup.iterrows():
        vid = row.get("video_id") or Path(row["video_file"]).stem
        if only and vid not in only:
            continue
        try:
            results.append(assess_video(row, videos_dir, out_dir))
        except Exception as ex:
            print(f"[{vid}] skipped: {ex}")
    if not results:
        raise SystemExit("No video could be assessed.")
    sysdef = systematic_defects(results)
    if not sysdef.empty:
        sysdef.to_csv(out_dir / "defects_across_videos.csv", index=False, encoding="utf-8-sig")
    rep = write_report(results, sysdef, out_dir)
    print(f"Report: {rep}")
    return rep
