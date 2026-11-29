# Code walkthrough: what goes where

Read this next to the three figures in `docs/figures/` (each in `_uk` and `_en` versions; regenerate with `python scripts/make_diagrams.py`):

* **Fig. 1, physical setup.** The machine, the camera, the light, and where each quantity lives in the image.
* **Fig. 2, program levels.** The pipeline split into 8 measurement levels, for both channels: the tracker and the gap method.
* **Fig. 3, real walkthrough.** Every stage of the tracker on the real video T02_003.

## 1. The folder map

```text
coilcv.py                    <- the only entry point a user needs (commands: demo, roi, assess, simulate, evaluate, params)
src/
  tracking/wire_tracker.py   <- Channel A, levels 1-4: from video frames to wire position, lag, layers, events
  analysis/process_check.py  <- level 5: spindle rpm, traverse speed, pitch, turns per layer (from the track)
  analysis/assess.py         <- levels 6-7: k, image quality, system parameters, recommendations, report.md
  vision/gap_detection.py    <- Channel B: the thesis gap method, eq. (10)-(47), one function per equation group
  utils/system_params.py     <- thesis eq. (48)-(67): k, N_D, sigma_S, G_max,min, frames per revolution
  synthetic/winding_sim.py   <- renders fake videos/profiles with known truth
  synthetic/evaluate.py      <- runs both channels on synthetic data and measures their error
  data/                      <- the author's lab log pipeline (Excel -> standardized CSV); not needed by users
config/camera_config.yaml    <- design values: k = 0.02 mm/px, wire 0.2 mm, slot 11.1 mm
templates/setup_template.csv <- the table a user fills in
examples/demo/               <- synthetic video + setup table for `coilcv.py demo`
results/experiments/               <- the author's results (report.md, DATA_GUIDE.md, per-video tables and plots)
tests/                       <- pytest: gap method equations, tracker event classes, synthetic stall
scripts/                     <- make_thesis_pack.py (upload pack for Claude chat), make_diagrams.py (Fig. 1-3)
```

## 2. What happens when you run `python coilcv.py assess ...`

The call chain, top to bottom. The level numbers are the rows of Fig. 2.

| step | level | function | what it does | output |
|---|---|---|---|---|
| 1 | 0 | [`coilcv.py: cmd_assess`](../coilcv.py) → [`assess.assess`](../src/analysis/assess.py) | reads the setup table and loops over the rows | – |
| 2 | 0 | `assess.assess_video` | per video: reads the table values (d_D, slot, rpm, ROI), `video_info` | – |
| 3 | 6 | `assess.quick_slot` | median band of 40 frames → slot edges in px → **k = slot_mm / slot_px** (eq. 48) | k |
| 4 | 1–4 | [`wire_tracker.track_video`](../src/tracking/wire_tracker.py) | the tracker, see section 3 | `wire_track_*.csv`, `wire_layers_*.csv`, `wire_events_*.csv`, plots |
| 5 | 6 | `assess.image_quality` | Laplacian variance (sharpness), share of saturated pixels, contrast above the band | quality numbers |
| 6 | 6 | [`system_params.evaluate`](../src/utils/system_params.py) | eq. (48)–(67) with the measured k, σ_c, fps and rpm | `system_params_*.csv` |
| 7 | 5 | [`process_check.process_metrics`](../src/analysis/process_check.py) | rpm from the wobble spectrum, traverse speed, pitch, turns per layer; compared with the log | `process_check_*.csv` |
| 8 | 7 | `assess.recommendations` | compares N_D, frames per revolution, view, glare and SNR with the targets → text | in `report.md` |
| 9 | 7 | `assess.systematic_defects` | groups the defects of all videos by winding layer and slot position | `defects_across_videos.csv` |
| 10 | 7 | `assess.write_report` | writes the summary table, per-video sections and recommendations | `report.md`, `summary.csv` |

## 3. Inside the tracker (`track_video`), level by level

| level | function | input → output | what to look at in Fig. 3 |
|---|---|---|---|
| 1, pixel | `read_band` | video → band of grey rows for every frame (`band_y`, optionally cropped by `band_x`), plus `nozzle_x` per frame from `nozzle_x_from_band` (HSV brass mask) | (a) green and red boxes |
| 1, pixel | `np.median(sample)` in `track_video` | 300 frames → **background**: everything that does not move (flanges, foam, nozzle body) | (b) middle strip |
| 1, pixel | `find_slot_edges` | background → slot edges = widest dark run in the column profile | (a) dashed lines |
| 1, pixel | `track_video` loop | `residual = max(frame - background, 0)`: only the moving wire is left | (b) bottom strip, (d) orange curve |
| 2, row | `track_frame` + `subpixel_peak` | each row → brightest residual pixel inside the slot → sub-pixel x_r (log-parabola for thin peaks, half-max centroid for wide ones) | (c) cyan dots |
| 3, frame | `track_frame` | x_r of all rows → robust line x(y) → `wire_x` at the band centre, `wire_tilt`, SNR | (c) white line, green dot |
| 4, series | `segment_layers` | wire_x over time → layer index, split where the direction reverses | (e) coloured layers |
| 4, series | `flag_anomalies` | frame-to-frame jump, deviation from a 0.5 s running median → `flag_jump`, `flag_residual`, `flag_lost` | – |
| 4, series | `flag_traverse_irregularity` | finds the real winding layers (full slot, slowest traverse) → deviation from the straight line (`flag_linear`) and local speed (`flag_speed`) | (e) |
| 4, series | `flag_wire_vs_nozzle` | `x_contact = wire_x + tilt·(band_top − y_ref)`, `lag = x_contact − nozzle_x`, deviation from the layer median → `flag_lag` | (f) |
| 4, series | `anomaly_events` + `classify_event` | consecutive flagged frames → events → class: `displacement_defect`, `flange_turnaround`, `tracking_artifact` or `minor` | (f) red span |
| 5, process | `process_check.spindle_frequency` | Welch spectrum of wire_x within each winding layer → peak = revolutions per second | (g) |

The thresholds are physical: `THRESHOLDS_MM = {jump 0.6, resid 0.4, linear 0.2, lag 0.5}` mm. `TrackerParams.from_mm(k)` converts them to px, so the same code works at 2 px per wire and at 10.

## 4. The gap method (Channel B), in thesis order

[`gap_detection.run`](../src/vision/gap_detection.py) calls these functions in order. Each function's docstring names its equations.

| equations | functions |
|---|---|
| (10) | `extract_roi`, `to_gray` |
| (11)–(14) | `slice_gray_equalize` |
| (15) | `median_filter` |
| (16) | `binarize` |
| (17)–(20) | `gradients`, `canny_edges` |
| (23) | `contour_points`, `top_contour` |
| (25)–(31) | `expansion_radius`, `find_extrema`, `merge_alternating` |
| (32) | `profile_type`, `remove_false_endpoints` |
| (33)–(43) | `mid_perpendicular`, `intersect`, `wire_centres` |
| (44)–(47) | `gaps` |
| (68)–(75) | `defect_stats` |

The full equation → code map, with the implementation choices: [thesis_equation_map.md](thesis_equation_map.md).

## 5. Hands-on tour (about 30 minutes)

Run these from the project folder with the project's Python (`.venv/bin/python`, or activate it with `source .venv/bin/activate`).

1. **See the whole thing work** (2 s):
   ```bash
   python coilcv.py demo
   ```
   Open `results/demo/report.md`. Then open `results/demo/synthetic_stall/wire_track_synthetic_stall.png`. The stall at 6.0–7.2 s is the ground truth in `examples/demo/ground_truth/sim_meta.json`.

2. **Make your own synthetic case and break it.** Make the wire 2× smaller in pixels, add a gap, and see what the report says:
   ```bash
   python coilcv.py simulate --out data/synthetic/try1 --k 0.1 --stall 6 1.5 --gap 9 0.1
   ```
   ```bash
   python coilcv.py assess --videos data/synthetic/try1 --setup data/synthetic/try1/setup.csv --out results/try1
   ```

3. **Step through the tracker on one frame** in Python. This is Fig. 3 by hand:
   ```python
   from pathlib import Path
   import numpy as np
   from src.tracking.wire_tracker import read_band, find_slot_edges, track_frame
   bands, fps, nozzle = read_band(Path("examples/demo/videos/synthetic_stall.mp4"), 184, 202, (248, 268))
   bg = np.median(bands[::10], axis=0)          # level 1: background
   slot = find_slot_edges(bg)                    # slot edges, px
   res = np.clip(bands[300] - bg, 0, None)       # level 1: residual of frame 300
   ys = np.arange(184, 202, dtype=float)
   print(slot, track_frame(res, int(slot[0]) - 4, int(slot[1]) + 4, ys, ys.mean(), 12))   # levels 2-3
   ```

4. **Read one real result end to end.** For T06:
   1. `results/experiments/report.md`, the T06 section;
   2. `results/experiments/T06_15cm_001/wire_track_T06_15cm_001.png`;
   3. `wire_events_T06_15cm_001.csv`: find the `displacement_defect` rows;
   4. `track_simplified_T06_15cm_001.csv`: look at the frames at those times.

5. **The gap method on one image:**
   ```bash
   python -m src.vision.gap_detection --help
   ```
   Then run the tests, which build profiles with known gaps:
   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -v
   ```

6. **Change a threshold and watch the effect.** Edit `THRESHOLDS_MM["lag"]` in `src/tracking/wire_tracker.py` (for example 0.5 → 0.3 mm). Re-run step 1 and compare the events table. Revert afterwards.

## 6. Where to change things

| you want to… | change |
|---|---|
| use other targets (px per wire, frames per revolution) | constants at the top of `src/analysis/assess.py` |
| change how sensitive defect detection is | `THRESHOLDS_MM` and `classify_event` in `src/tracking/wire_tracker.py` |
| add a recommendation | `recommendations()` in `src/analysis/assess.py` |
| add a column to the setup table | `SETUP_COLUMNS` + read it in `assess_video` |
| change the thesis design scenarios | `src/utils/system_params.py`, `main()` |
| regenerate the thesis figures | `scripts/make_diagrams.py` |
