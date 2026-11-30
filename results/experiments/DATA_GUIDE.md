# Lab data and results of the experimental stage: usage guide

These are the author's first recordings of a coil winding machine. All were taken with an iPhone 15 (4K, 60 fps) in front view, about 15 cm from the coil. The wire is 0.2 mm and the slot is 11.1 mm wide.

The raw videos are **not** in the repository. Everything below was produced from them with:

```bash
python coilcv.py assess --videos <raw video folder> --setup results/experiments/setup.csv --out results/experiments
```

## Files

| file | what it is |
|---|---|
| `../../data/public/lab_test_log.csv` | Test log of all 12 tests of the experimental stage: camera setup, lighting, machine program. The `analysed` column marks the 3 tests analysed here. Simplified, English copy of the private Excel log. |
| `setup.csv` | Input table for `coilcv.py assess`, with the ROI coordinates found for each video. Same format as `templates/setup_template.csv`. |
| `report.md` | **Start here.** Summary, the defect that repeats across videos, per-video quality, process check, recommendations. |
| `summary.csv` | One row per video: everything in the report summary, machine-readable. |
| `defects_across_videos.csv` | Displacement defects grouped by winding layer and position in the slot. `systematic = True` means the defect appears in ≥ 2 videos. |
| `<video_id>/track_simplified_<video_id>.csv` | Wire track, one row per frame (see columns below). |
| `<video_id>/wire_events_<video_id>.csv` | Anomaly events with class: `displacement_defect`, `flange_turnaround`, `tracking_artifact` or `minor`. |
| `<video_id>/wire_layers_<video_id>.csv` | Traverses between direction reversals. `winding_layer = True` means a full flange-to-flange winding layer. |
| `<video_id>/process_check_<video_id>.csv` | Video-measured spindle rpm, layers, turns per layer and pitch, compared with the log. |
| `<video_id>/system_params_<video_id>.csv` | Thesis eq. (48)–(67) for this video: k, N_D, σ_S, minimum detectable gap, frames per revolution. |
| `<video_id>/wire_track_<video_id>.png` | Plot of the wire position, nozzle, lag and flagged events over time. |
| `<video_id>/wire_overlay_<video_id>.jpg` | Sample frames with the detected wire and nozzle drawn on top. |

## Track columns (`track_simplified_*.csv`)

All x values are in pixels, measured from the left edge of the analysed crop (`band_x[0]` in `setup.csv`). Convert to mm with `k_mm_per_px` from `summary.csv`.

| column | meaning |
|---|---|
| `time_s`, `frame` | time from the start of the video, frame index |
| `wire_x_px` | wire position at the centre row of the wire band (empty = wire not found) |
| `wire_pos_norm` | position in the slot, 0 = left flange, 1 = right flange |
| `wire_tilt_px_per_row` | wire tilt (x change per image row) in the free span |
| `nozzle_x_px` | centre of the brass guide nozzle |
| `lag_px` | wire contact point minus nozzle position: how far the wire lags the guide |
| `lag_dev_px` | lag minus its median in this layer; large values are a displacement |
| `layer` | traverse index (changes at each direction reversal) |
| `winding_layer` | True inside a full winding layer |
| `anomaly` | True if any anomaly flag is set on this frame |

The full tracks (27 columns, including every flag) stay with the author. Rerun `assess` to regenerate them.

## Load in Python

```python
import pandas as pd
s = pd.read_csv("results/experiments/summary.csv")
k = s.set_index("video_id").k_mm_per_px["T06_15cm_001"]
t = pd.read_csv("results/experiments/T06_15cm_001/track_simplified_T06_15cm_001.csv")
t["wire_x_mm"] = t.wire_x_px * k
t[t.winding_layer].plot(x="time_s", y="wire_x_mm")
```

## Main findings

* **Systematic defect.** It appears in all 3 videos: winding layer 2 at 0.86 of the slot width, about 1.5 mm from the right flange. The wire stalls behind the guide for 3–4 s, with the lag deviating 16–18 px (≈ 1.9 mm). Because it recurs at the same place, the cause is in the process, not the camera.
* **Spindle speed matches the program.** Video vs program: 300 vs 300 rpm, 150 vs 150 rpm, and 139 vs 150 rpm (T07). The 139 for T07 is the median of two layers: 150 rpm in the second layer and 128 rpm in the first. The 128 rpm peak is not the spindle: the nozzle position oscillates at the same frequency (wire–nozzle coherence 0.72), which coil run-out cannot cause, and the guide is not slower in that layer. It is an oscillation of the guide. In the first layer of T06 the spindle peak is weak as well.
* **Fewer turns per layer than programmed, in one direction only.** `process_check` gives 53.5 (T02_003), 52.7 (T06) and 47.5 (T07) turns per layer against 55.5 in the program; these use the mean pitch of both layers (and for T07 the 139 rpm above). A count that does not depend on the pixel scale (time the guide moves across the layer × spindle speed) shows that the shortfall is in the layers wound right to left: 53.8, 48.1 and 47.7 turns, pitch 0.214–0.224 mm. The layers wound left to right give 55.8, 55.4 and 53.6 turns, pitch 0.199–0.205 mm, i.e. tight winding as programmed. Right to left the guide moves 7–10 % faster at the same spindle speed (in T02 the spindle peak is clear in both layers). The cause is in the motion program or the guide mechanics and cannot be found from the video. This does not by itself prove gaps between turns.
* **Gap method not possible with these recordings.** The pixel scale is k = 0.098–0.116 mm/px, i.e. 1.7–2.0 px per wire. That is enough for tracking the wire, but the thesis gap method needs ≥ 10 px per wire, which means about ×5 more magnification.

## Notes on the lab log

* `spindle_rpm`: the original log gave 150 for T02_002 and T02_003. These are crops of the same 300 rpm video as T02_001, so the value is corrected to 300.
* `layers_programmed = 3`, but 111 turns at 55.5 per layer is 2 full layers. The video shows 2 winding layers.
* `wire_diameter_mm`: the raw Excel log has a column header "Wire size 0.9 mm". It is not used; d_D = 0.2 mm comes from `config/camera_config.yaml`. The video agrees: the left-to-right layers have a pitch of 0.199–0.205 mm.
* T04, T05 and T08: the video files are missing.

## Reproducing these results (OpenCV version)

The iPhone clips store the camera rotation in the file. OpenCV 4.6 and OpenCV ≥ 5 used to turn the frames in opposite directions (180° apart), so the ROI rows in `setup.csv` pointed at different parts of the frame depending on the installed OpenCV. Since commit "Video orientation independent of the OpenCV version" coilcv reads the rotation from the file itself (`src/utils/video_io.py`) and always turns the frame the way these results were made: the coil is at the top of the frame and the nozzle below it.

Re-running `python coilcv.py assess --videos <raw videos> --setup results/experiments/setup.csv`:

| OpenCV | result |
|---|---|
| 4.6 (the version these results were made with) | `summary.csv` and `defects_across_videos.csv` identical |
| 5.1 | the systematic defect is found in all 3 videos at the same place and time (layer 2, 0.85–0.87 of the slot, lag 17–19 px); k changes by < 1 %. T06 shifts: spindle speed from the video 120 instead of 150 rpm, and one extra short event (0.58 of the slot, lag 4 px) |

The remaining difference comes from how the two versions decode the colour of the 10-bit HDR iPhone video (about 20 grey levels), not from the geometry.
