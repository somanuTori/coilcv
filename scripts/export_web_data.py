"""Export the numbers the project site (coilcv-site) shows, as JSON. Needs no raw videos, so it runs in CI.

    python scripts/export_web_data.py                       # -> web_data/
    python scripts/export_web_data.py --out ../coilcv-site/data --assets ../coilcv-site/assets

Every file carries no derived logic of its own: values are read from results/ or computed by the same
functions the analysis uses (system_params.evaluate, plan_setup). parity.json lets the site check that
its JavaScript port of eq. (48)-(67) and the camera model gives the same numbers as Python.
"""
from __future__ import annotations

import argparse
import shutil
import importlib
import inspect
import json
import math
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import assess  # noqa: E402
from src.tracking.wire_tracker import THRESHOLDS_MM  # noqa: E402
from src.utils import system_params as sp  # noqa: E402

DAY = ROOT / "results" / "experiments"
SYN = ROOT / "results" / "synthetic"
REPLAY_VID, REPLAY_FPS = "T02_15cm_003", 20


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 12)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.replace({np.nan: None}).to_dict(orient="records"))


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def meta() -> dict:
    return {"coilcv_commit": _git("rev-parse", "HEAD"), "coilcv_tag": _git("describe", "--tags", "--always"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "repo": "https://github.com/somanuTori/coilcv"}


def targets() -> dict:
    return {"TARGET_PX_PER_WIRE_GAP": assess.TARGET_PX_PER_WIRE_GAP, "MIN_PX_PER_WIRE_TRACK": assess.MIN_PX_PER_WIRE_TRACK,
            "MIN_FRAMES_PER_REV": assess.MIN_FRAMES_PER_REV, "MAX_CLIPPED_FRACTION": assess.MAX_CLIPPED_FRACTION,
            "MIN_WIRE_SNR": assess.MIN_WIRE_SNR, "MAX_LOST_FRACTION": assess.MAX_LOST_FRACTION,
            "THRESHOLDS_MM": THRESHOLDS_MM, "K_DESIGN": sp.K_DESIGN, "K_RANGE": sp.K_RANGE, "N_D_MIN": sp.N_D_MIN,
            "SLOT_FOV_MARGIN": sp.SLOT_FOV_MARGIN}


def cameras() -> list[dict]:
    return [asdict(c) for c in sp.CAMERAS]


def _num_only(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float, bool)) or v is None}


def parity() -> dict:
    rng = np.random.default_rng(48)
    ev = [sp.THESIS, sp.THESIS_049, sp.MEASURED]
    for n in range(17):
        ev.append(sp.Inputs(f"random {n}", L_mm=float(rng.uniform(5, 50)), P_px=float(rng.uniform(100, 4000)),
                            d_wire_mm=float(rng.uniform(0.05, 1.0)), sigma_c_px=float(rng.uniform(0.05, 1.0)),
                            fps=float(rng.choice([25, 30, 50, 60, 120, 240])), rpm=float(rng.uniform(50, 1500)),
                            frames_per_rev_req=float(rng.choice([1, 3, 5]))))
    plans = []
    for c in sp.CAMERAS:
        for mi in range(len(c.modes)):
            for li in range(len(c.lenses)):
                for d in (60.0, 150.0, 300.0):
                    args = dict(cam_id=c.id, mode_i=mi, lens_i=li, distance_mm=d, d_wire_mm=0.2, rpm=300.0)
                    plans.append({"inputs": args, "outputs": _num_only(sp.plan_setup(**args))})
    return {"evaluate": [{"inputs": asdict(i), "outputs": _num_only(sp.evaluate(i))} for i in ev],
            "plan_setup": plans}


def system_params() -> dict:
    return {"scenarios": [{"inputs": asdict(i), "outputs": sp.evaluate(i)} for i in (sp.THESIS, sp.THESIS_049, sp.MEASURED)],
            "k_sweep": _records(sp.k_sweep())}


def sweeps() -> tuple[dict, dict]:
    tr = pd.read_csv(SYN / "tracker_sweep.csv")
    pr = pd.read_csv(SYN / "profile_sweep.csv")
    return ({"source": "results/synthetic/tracker_sweep.csv", "rows": _records(tr)},
            {"source": "results/synthetic/profile_sweep.csv", "rows": _records(pr)})


def experiments() -> dict:
    rd = lambda f: _records(pd.read_csv(DAY / f, encoding="utf-8-sig"))  # noqa: E731
    out = {"summary": rd("summary.csv"), "setup": rd("setup.csv"), "defects_across_videos": rd("defects_across_videos.csv"),
           "videos": {}}
    for s in out["summary"]:
        vid = s["video_id"]
        d = DAY / vid
        out["videos"][vid] = {
            "process_check": _records(pd.read_csv(d / f"process_check_{vid}.csv", encoding="utf-8-sig")),
            "events": _records(pd.read_csv(d / f"wire_events_{vid}.csv", encoding="utf-8-sig")),
            "layers": _records(pd.read_csv(d / f"wire_layers_{vid}.csv", encoding="utf-8-sig")),
            "recommendations": assess.recommendations(s),
        }
    return out


def replay(vid: str = REPLAY_VID, fps_out: int = REPLAY_FPS) -> dict:
    s = pd.read_csv(DAY / "summary.csv", encoding="utf-8-sig").set_index("video_id").loc[vid]
    k = float(s.k_mm_per_px)
    tr = pd.read_csv(DAY / vid / f"track_simplified_{vid}.csv")
    fps = 1 / np.median(np.diff(tr.time_s))
    tr = tr.iloc[::max(1, round(fps / fps_out))]
    lag_med = tr.lag_px[tr.winding_layer].median()
    r = lambda v, n=3: [None if pd.isna(x) else round(float(x), n) for x in v]  # noqa: E731
    return {"video_id": vid, "k_mm_per_px": k, "fps": fps_out, "slot_px": float(s.slot_px),
            "lag_median_mm": round(float(lag_med * k), 4),
            "t": r(tr.time_s, 3), "pos_norm": r(tr.wire_pos_norm, 4),
            "wire_mm": r(tr.wire_x_px * k), "nozzle_mm": r(tr.nozzle_x_px * k),
            "lag_dev_mm": r(tr.lag_dev_px * k), "layer": tr.layer.astype(int).tolist(),
            "winding_layer": tr.winding_layer.astype(bool).tolist(), "anomaly": tr.anomaly.astype(bool).tolist(),
            "events": _records(pd.read_csv(DAY / vid / f"wire_events_{vid}.csv", encoding="utf-8-sig"))}


EDGE = ROOT / "results" / "edge"
EDGE_VID = "T02_15cm_003"


def edge() -> dict:
    """YOLO on the Raspberry Pi CM4 (thesis section 4.6), read from results/edge/. The variant table is assembled
    the same way as the thesis table: accuracy and events on the test video T02, speed measured on the module."""
    rd = lambda f: pd.read_csv(EDGE / f)  # noqa: E731
    pos = rd("test_position.csv").query("video == @EDGE_VID and object == 'wire'").set_index("method")
    ev = rd("test_events.csv").query("video == @EDGE_VID").set_index("method")
    bench = rd("bench_pi.csv").query("threads == 3").set_index("model")
    small = rd("small_input_pi.csv").set_index("imgsz")
    q8 = rd("int8_pi.csv").set_index("model")

    def ev_of(m: str) -> dict:
        e = ev.loc[m]
        return {"events": str(e.list), "false_events": int(e.false_events), "detected": bool(e.matched)}

    rows = [{"variant": "coilcv tracker (reference)", "found_pct": 100.0, "diff_mm": None, "fps_cm4": None, **ev_of("coilcv")}]
    for name, m, fps in [("YOLO26n, 320, filtered", "yolo26n+filter", bench.at["yolo26n_wire", "fps"]),
                         ("YOLO11n, 320, no filter", "yolo11n", small.at[320, "fps_pi_3thr"]),
                         ("YOLO11n, 320, filtered", "yolo11n+filter", small.at[320, "fps_pi_3thr"])]:
        rows.append({"variant": name, "found_pct": pos.at[m, "found_%"], "diff_mm": pos.at[m, "median_mm"], "fps_cm4": fps, **ev_of(m)})
    for name, r in [("YOLO11n, 256, filtered", small.loc[256]), ("YOLO11n, 224, filtered", q8.loc["yolo11n_wire_224"]),
                    ("YOLO11n, 224, int8", q8.loc["yolo11n_wire_224_int8"])]:
        rows.append({"variant": name, "found_pct": r["wire_found_%"], "diff_mm": r.wire_err_median_mm, "fps_cm4": r.fps_pi_3thr,
                     "events": r.list if isinstance(r.list, str) else "missed", "false_events": int(r.false_events),
                     "detected": bool(r.matched)})
    run = EDGE / "runtime" / "demo_realtime"
    summ = json.loads((run / "summary.json").read_text())
    fr = pd.read_csv(run / "frames.csv")
    ref = ev.at["coilcv", "list"].split("s")[0].split("-")
    defect = fr.time_s[fr.status == "DEFECT"]
    sel = rd("model_selection.csv")
    return {
        "board": "Raspberry Pi Compute Module 4 (4 GB, 4x Cortex-A72 1.5 GHz, 32-bit OS)",
        "test_video": EDGE_VID, "chosen": "YOLO11n, 224, filtered",
        "model_selection": _records(sel[["model", "params_M", "coco_mAP50_95", "GFLOPs_320", "fps_pi4_320", "ram_pi4_MB_320", "fits"]]),
        "dataset": _records(rd("dataset_summary.csv")), "training": _records(rd("training_summary.csv")),
        "variants": _records(pd.DataFrame(rows)),
        "fps_vs_threads": _records(rd("bench_pi_small.csv")[["model", "threads", "fps", "rss_MB", "temp_end_C"]]),
        "synthetic_test": _records(rd("test_position.csv").query("video != @EDGE_VID and object == 'wire'")[["method", "found_%", "median_mm"]]),
        "runtime": {"summary": summ, "reference_event_s": [float(ref[0]), float(ref[1])],
                    "defect_state_from_s": float(defect.min()) if len(defect) else None,
                    "t": fr.time_s.round(2).tolist(), "dev_mm": [None if pd.isna(v) else round(float(v), 3) for v in fr.dev_mm],
                    "status": fr.status.tolist(), "speed_factor": fr.speed_factor.round(3).tolist()},
        "source": "results/edge/",
    }


# Measurement levels of Fig. 2 (docs/figures/fig2_program_levels_en.png). Function links get their line
# numbers at export time, so they stay correct when the code moves.
PIPELINE = [
    (0, "Input", "files", [
        ("A", "Video + setup table", "all frames, fps; ROI band_y, band_x, nozzle_band_y; d_D, slot L, rpm, turns/layer",
         ["src.analysis.assess:assess", "src.analysis.assess:assess_video"]),
        ("B", "One profile image", "silhouette of the outer layer on a background plate; k, d_D, G_max",
         ["src.vision.gap_detection:extract_roi"])]),
    (1, "Pixel", "grey level", [
        ("A", "Static scene removal", "background = temporal median of 300 frames; residual = max(frame - background, 0); nozzle by HSV brass mask",
         ["src.tracking.wire_tracker:read_band", "src.tracking.wire_tracker:find_slot_edges", "src.tracking.wire_tracker:nozzle_x_from_band"]),
        ("B", "Pre-processing, eq. (10)-(20)", "grey (10), slice-grey equalisation (11)-(14), median (15), Otsu (16), Canny (17)-(20)",
         ["src.vision.gap_detection:slice_gray_equalize", "src.vision.gap_detection:binarize", "src.vision.gap_detection:canny_edges"])]),
    (2, "Image row / contour", "px", [
        ("A", "Wire centre in every row", "argmax of the residual inside the slot, sub-pixel peak: x_r per row",
         ["src.tracking.wire_tracker:subpixel_peak"]),
        ("B", "Top contour, eq. (23)", "upper envelope y(x) of the turns", ["src.vision.gap_detection:top_contour"])]),
    (3, "Frame / object", "px, px/row", [
        ("A", "Wire line and nozzle per frame", "robust line x(y); wire_x, tilt, x_contact; lag = x_contact - nozzle_x",
         ["src.tracking.wire_tracker:track_frame"]),
        ("B", "Turn centres, eq. (25)-(43)", "extrema with radius m, false endpoints removed, centre = intersection of bisectors",
         ["src.vision.gap_detection:find_extrema", "src.vision.gap_detection:remove_false_endpoints", "src.vision.gap_detection:wire_centres"])]),
    (4, "Time series / layer", "px, s, events", [
        ("A", "Trajectory, layers, events", "layers at direction reversals; flags jump, residual, linear, speed, lag; event classes",
         ["src.tracking.wire_tracker:segment_layers", "src.tracking.wire_tracker:flag_wire_vs_nozzle", "src.tracking.wire_tracker:classify_event"]),
        ("B", "Gaps and defect statistics, eq. (44)-(47), (68)-(75)", "s_i, S_i = k s_i, G_i = S_i - d_D; D_i = 1 if G_i > G_max",
         ["src.vision.gap_detection:gaps", "src.vision.gap_detection:defect_stats"])]),
    (5, "Process", "Hz, rpm, px/turn", [
        ("A", "Process from video only", "rpm from the wobble spectrum, traverse speed, pitch, turns per layer vs the log",
         ["src.analysis.process_check:spindle_frequency", "src.analysis.process_check:process_metrics"])]),
    (6, "System / setup", "mm/px, mm, frames/rev", [
        ("AB", "System parameters, eq. (48)-(67)", "k, N_D, sigma_S, G_max,min, frames per revolution, n_max; image quality",
         ["src.utils.system_params:evaluate", "src.analysis.assess:quick_slot", "src.analysis.assess:image_quality",
          "src.utils.system_params:plan_setup"])]),
    (7, "Across videos + report", "mm, recommendations", [
        ("AB", "Systematic defects and report", "same place in >= 2 videos = systematic; recommendations; report.md",
         ["src.analysis.assess:systematic_defects", "src.analysis.assess:recommendations", "src.analysis.assess:write_report"])]),
]


def pipeline(ref: str | None) -> dict:
    base = f"https://github.com/somanuTori/coilcv/blob/{ref or 'master'}"
    levels = []
    for lvl, name, unit, blocks in PIPELINE:
        bl = []
        for ch, title, what, funcs in blocks:
            links = []
            for f in funcs:
                mod, fn = f.split(":")
                obj = getattr(importlib.import_module(mod), fn)
                line = inspect.getsourcelines(obj)[1]
                path = mod.replace(".", "/") + ".py"
                links.append({"name": f"{mod.split('.')[-1]}.{fn}", "url": f"{base}/{path}#L{line}"})
            bl.append({"channel": ch, "title": title, "what": what, "functions": links})
        levels.append({"level": lvl, "name": name, "unit": unit, "blocks": bl})
    return {"levels": levels}


def site_assets() -> dict[str, Path]:
    """Files the site shows, published path (under assets/) -> source in coilcv. All committed in coilcv,
    because making them needs the raw videos, which CI does not have."""
    m = {f"img/{p.name}": p for p in sorted((ROOT / "docs" / "figures").glob("fig[0-3]_*_en.png"))}
    m["img/lab_stall_en.png"] = ROOT / "docs" / "figures" / "fig4a_lab_stall_en.png"
    m.update({f"img/{p.name}": p for p in sorted(SYN.glob("*_sweep.png"))})
    m.update({f"img/{p.name}": p for p in sorted(DAY.glob("*/wire_track_*.png"))})
    m.update({f"img/{p.name}": p for p in sorted((ROOT / "docs" / "figures" / "edge").glob("*_en.png"))})
    m["img/yolo_pi_screen.png"] = ROOT / "results" / "edge" / "runtime" / "demo_screen.png"
    m["img/yolo_dataset.jpg"] = ROOT / "results" / "edge" / "dataset_contact_sheet.jpg"
    m.update({f"video/{p.name}": p for p in sorted((ROOT / "docs" / "media").glob("coilcv_demo.*"))})
    return m


def copy_assets(dest: Path) -> None:
    for rel, src in site_assets().items():
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        print(f"assets/{rel}  {out.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "web_data")
    ap.add_argument("--assets", type=Path, help="also copy figures and the demo video here (the site's assets/)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tr, pr = sweeps()
    m = meta()
    files = {"meta": m, "pipeline": pipeline(m["coilcv_commit"]), "targets": targets(), "camera_presets": cameras(), "parity": parity(),
             "system_params": system_params(), "tracker_sweep": tr, "profile_sweep": pr, "experiments": experiments(),
             "replay_T02": replay(), "edge": edge()}
    for name, obj in files.items():
        p = a.out / f"{name}.json"
        p.write_text(json.dumps(_clean(obj), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"{p.relative_to(a.out.parent) if a.out.parent in p.parents else p}  {p.stat().st_size / 1e3:.1f} kB")
    if a.assets:
        copy_assets(a.assets)


if __name__ == "__main__":
    main()
