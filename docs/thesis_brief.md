# Thesis brief: results from the code (for writing in Claude chat)

**Read this file first.** It is the single source of numbers for the thesis text. Every number here comes from the code in the coilcv repository; the files in `tables/` and `figures/` are the evidence. Do not invent values, references or experiments that are not in this pack. If something is missing, say "TODO: measure".

## 1. Topic and framing

* Title (UA): «Система комп'ютерного зору для контролю зміщення дроту в процесі намотування котушок».
* Title (EN): *Computer Vision System for Wire Displacement Control in Coil Winding Process*.
* Level: master's thesis, research. The thesis text is written in **Ukrainian**.
* The thesis is about wire **displacement**: where the laid wire is, compared with where the guide (nozzle) puts it.
* There are two complementary measurement channels:
  1. **Wire tracker** (front view). It measures wire position, tilt, lag behind the nozzle, layers and displacement events. It works on the existing recordings.
  2. **Gap method** (profile view, Sun et al. 2023), thesis eq. (10)–(47). It measures the gap G_i between neighbouring turns. It needs ≥ 10 px per wire, which the existing recordings do not reach.
* The system parameters, eq. (48)–(67), connect the two channels to the camera choice: pixel scale k, pixels per wire N_D, σ_S, minimum detectable gap, and frames per revolution.

## 2. Setup and data

* Machine program: 111 turns, 55.5 turns per layer (2 full layers), 150 or 300 rpm, counterTorque 40, settleTime 0.2, looseEndRots 2.
* Wire: d_D = 0.2 mm. Slot width: 11.1 mm.
* Camera: iPhone 15, 4K, 60 fps, about 15 cm, front view. Lighting: ceiling lamp, side daylight, or microscope lamps (table `lab_test_log_day01.csv`).
* Analysed videos:
  * D01_T02_15cm_003: 300 rpm, crop with the nozzle;
  * D01_T06_15cm_001: 150 rpm, 75°, side daylight;
  * D01_T07_15cm_001: 150 rpm, 75°, microscope lamps.
* Of 12 planned tests, 6 have usable videos. 3 of those are analysed in full. T04, T05 and T08 have no video files.

## 3. Design decision: pixel scale

* k = 0.02 mm/px (eq. 49: k = 10 mm / 500 px). It follows from N_D ≥ 10 (eq. 49a–b), k_max = d_D / 10. The allowed range is 0.015–0.025 mm/px.
* Table `k_selection.csv`:

| k, mm/px | N_D, px | σ_S, mm | G_max,min, mm | field of view at 3840 px, mm |
|---|---|---|---|---|
| 0.040 | 5 | 0.028 | 0.085 | 153.6 (rejected) |
| 0.025 | 8 | 0.018 | 0.053 | 96.0 |
| **0.020** | **10** | **0.014** | **0.042** | **76.8 (design)** |
| 0.015 | 13.3 | 0.011 | 0.032 | 57.6 |

* The existing recordings have k = 0.098–0.116 mm/px, i.e. N_D = 1.7–2.0 px. Reaching the design k needs about ×5 magnification.

## 4. Validation on synthetic data (ground truth known)

Simulator: `src/synthetic/winding_sim.py`. It renders a front-view video with guide, wire, lag, wobble, stalls, gaps, blur, noise and glare, and profile silhouettes for the gap method.

**Wire tracker** (`tracker_sweep.csv`, figure `tracker_sweep.png`):

* Grid: k = 0.1–0.02 mm/px (2–10 px per wire), blur 0.8 and 2 px, glare 0 and 0.8. Each video contains a 1.2 s stall.
* Position RMSE: 4.3 µm at 2 px/wire, 2.1 µm at 4, 1.6 µm at 5.7, 1.0 µm at 10. That is well below the thesis σ_S = 14 µm. Blur and glare change it by at most 2 µm.
* The stall was detected in all 20 runs. One false event appeared at 2.9 px/wire, in all 4 runs at that scale. That is the only false positive.

**Thesis gap method** (`profile_sweep.csv`, figure `profile_sweep.png`; 8 repetitions; threshold G_max = 0.042 mm):

| px per wire | result |
|---|---|
| 2 | turns not resolved |
| 4 | fails; up to 2.5 false defects per profile |
| 6–8 | detection improves, but false defects remain (0.25–1.9 per profile) |
| **10** | correct: G = 0.02 mm not flagged, G ≥ 0.04 mm always flagged, no false defects up to G = 0.12 mm |
| 14–20 | no false defects, but 0.04 mm is measured as 0.034–0.035 mm, i.e. missed at the threshold |

* Systematic bias: small gaps are overestimated by about +0.01 mm, large gaps underestimated (0.20 → 0.14–0.17 mm). The cause is the plateau median of the wide gap's valley point (text after eq. 31).
* Conclusion: **N_D ≥ 10 is necessary**, which confirms eq. (52)–(53) quantitatively.

## 5. Results on real recordings (Day 1)

Source: `report.md`, `summary.csv`, `defects_across_videos.csv`, `process_check_*.csv`.

| video | k, mm/px | px per wire | frames/rev | tracked | rpm video / program | turns/layer video / program |
|---|---|---|---|---|---|---|
| T02_003 | 0.098 | 2.0 | 12 | 100 % | 300 / 300 | 53.5 / 55.5 |
| T06 | 0.114 | 1.8 | 24 | 100 % | 150 / 150 | 52.7 / 55.5 |
| T07 | 0.116 | 1.7 | 24 | 100 % | 139 / 150 | 47.5 / 55.5 |

* **Spindle speed is measured from the video alone.** It is the per-revolution wobble frequency of the wire position, from a Welch spectrum. It agrees with the program within 0–1 % for T02 and T06, and 7 % for T07.
* **Pitch is larger than the wire diameter.** The measured turns per layer are 3.6–14 % below the program. Either the winding is not fully tight or the program value is not reached. The pitch-based k (0.094 / 0.108 / 0.099) is smaller than the slot-based k accordingly.
* **Systematic displacement defect.** It appears in **all three videos** at the same place: winding layer 2, at 0.86 of the slot (about 1.5 mm from the right flange). The wire stops following the nozzle for 3–4 s, with the lag deviating 16–18 px (≈ 1.6–2.0 mm). Because it is the same place in different runs, lighting and speeds, the cause is in the process, not the camera. Hypothesis: the start bump from looseEndRots = 2 plus the dwell. To be confirmed.
* Other events: one short traverse non-linearity in T06 (layer 1, position 0.30, 1.1 s, 0.23 mm). Flange turnarounds are reported separately and not counted as defects.
* **Gap method on the real recordings: not applicable.** These are front views at 1.7–2.0 px per wire. The thesis method needs a profile view with a background plate (scheme 6) and k ≈ 0.02 mm/px.

## 6. Contribution of the work (suggested wording, to be refined)

1. A reference implementation of the thesis gap method, eq. (10)–(47), with tests; equation-to-code map in `thesis_equation_map.md`.
2. A wire displacement tracker for the front view:
   * temporal-median background subtraction;
   * sub-pixel peak per row and robust line fit;
   * layer segmentation;
   * nozzle detection and lag;
   * event classes, with thresholds in mm so they do not depend on resolution.
3. Process check from video only: spindle speed, pitch, turns per layer.
4. A synthetic benchmark with ground truth, showing the operating limits of both methods (≥ 2 px per wire for tracking, ≥ 10 for gaps).
5. A setup-assessment tool (`coilcv.py assess`): it turns a user's videos and setup table into a report with the needed magnification, distance, fps, view and lighting.
6. Experimental finding: a systematic displacement defect at a fixed slot position.

## 7. Limitations and open items

* Only 3 real videos, all front view, 1.7–2.0 px per wire. There are no profile-view recordings, so the gap method is validated on synthetic data only.
* No independent ground truth for the real videos, such as a microscope measurement of the coil or a counted number of turns.
* The scale k comes from the slot width taken from the program (11.1 mm), not from a calibration target.
* The cause of the systematic defect is a hypothesis.
* Recommended next experiment: profile view at k ≈ 0.02 mm/px with a matte background plate and light at 90°.

## 8. Files in this pack

* `docs/`:
  * `thesis_equation_map.md`: equation → function map, implementation choices, decisions; in Ukrainian;
  * `DATA_GUIDE.md`: meaning of every results file and column;
  * `README.md`: how the tool is used.
* `tables/`: `summary.csv`, `defects_across_videos.csv`, `process_check_*.csv`, `system_params*.csv`, `k_selection.csv`, `tracker_sweep.csv`, `profile_sweep.csv`, `lab_test_log_day01.csv`.
* `figures/`:
  * `wire_track_*.png`: track plots (wire, nozzle, lag, events);
  * `wire_overlay_*.jpg`: sample frames with detections;
  * `tracker_sweep.png`, `profile_sweep.png`: synthetic validation;
  * `gap_stages_*.png`: stages of the gap method on a real frame;
  * `wire_event_31s_*`: close-up of the systematic defect in T02_003.
* `report_day01.md`: the full generated report.
* `figures/fig1_physical_setup_uk.png`, `fig2_program_levels_uk.png`, `fig3_real_walkthrough_uk.png`: explanatory figures for the method chapter. Fig. 1 is the physical setup and the measured quantities. Fig. 2 is the program split into measurement levels 0-7 for both channels. Fig. 3 is every stage of the tracker on T02_003. English versions are in the repository, `docs/figures/*_en.png`.
