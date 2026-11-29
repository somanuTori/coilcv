# coilcv — Computer Vision System for Wire Displacement Control in Coil Winding

Master's thesis project: *Система комп'ютерного зору для контролю зміщення дроту в процесі намотування котушок*.

<p align="center">
  <img src="docs/media/coilcv_demo.gif" width="760" alt="coilcv tracking the wire on a real recording: the wire stalls while the guide nozzle moves on">
</p>
<p align="center"><sub>Real recording, 4K phone at 15 cm (2 px per wire). coilcv tracks the wire contact point (o) and the guide nozzle (x) in every frame. At t = 31 s the wire stops following the guide: a <b>displacement defect</b>. The same defect appears at the same slot position in all three recordings.</sub></p>

**Author:** Solomiia Serant · **Supervisor:** Yuryi Homa · Lviv Polytechnic National University, 2026

**Project page:** [somanutori.github.io/coilcv-site](https://somanutori.github.io/coilcv-site/) · **Setup planner:** [Coil Winder Lab](https://somanutori.github.io/coilcv-site/lab/) · **Thesis:** *in preparation* · **Data guide:** [results/experiments/DATA_GUIDE.md](results/experiments/DATA_GUIDE.md)

Point a camera at your coil winding machine, record a few runs, fill in one table, and get a report that says:

* what your camera setup can measure: pixel scale *k*, pixels per wire, frames per revolution, measurement uncertainty;
* where the wire was **displaced** during winding (lag behind the guide nozzle, stalls, non-linear traverse), and whether the same defect repeats across runs (systematic);
* whether the measured process matches your log (spindle rpm, layers, turns per layer);
* **what to change in the setup**: magnification or distance, fps, view, lighting, background.

## Architecture

![coilcv system architecture](docs/figures/fig0_architecture_en.png)

The camera films the free wire span between the guide nozzle and the coil. coilcv reads the video and the setup table (machine program, wire, slot, ROI), and measures the wire, the process and the setup quality. It then writes a report that says what to change. The physical setup is in [Fig. 1](docs/figures/fig1_physical_setup_en.png). The program, level by level, is in [Fig. 2](docs/figures/fig2_program_levels_en.png).

## Quick start (1 minute)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python coilcv.py demo              # -> results/demo/report.md
```

The demo uses a synthetic winding video (`examples/demo/videos/synthetic_stall.mp4`) with a known wire stall at t = 6.0–7.2 s. The ground truth is in `examples/demo/ground_truth/`. The report should show one displacement defect at that time.

## Assess your own machine

1. Put your videos in a folder, e.g. `my_videos/`.
2. Copy `templates/setup_template.csv` to `my_setup.csv`. Add one row per video:

   | column | meaning |
   |---|---|
   | `video_file` | file name, relative to the videos folder |
   | `camera`, `resolution`, `fps`, `distance_cm`, `zoom`, `angle_deg`, `lighting`, `background` | your setup; `distance_cm` is used to compute the recommended distance |
   | `view` | `front` (camera looks at the coil and the wire span to the nozzle) or `profile` (camera tangent to the layer edge, needed for direct gap measurement) |
   | `wire_diameter_mm`, `slot_width_mm` | the slot width (between the flanges) gives the pixel scale *k* |
   | `spindle_rpm`, `turns_per_layer`, `layers` | from the machine program; checked against the video |
   | `band_y`, `band_x`, `nozzle_band_y` | ROI in pixels; set them with the `roi` command below |

3. Mark the ROI on each video (a window opens; drag a box, then press ENTER):

   ```bash
   python coilcv.py roi --video my_videos/run1.mp4 --setup my_setup.csv
   ```

   * Box 1, **wire band**: the free wire span between the bottom of the coil and the nozzle tip, wide enough to include both flanges.
   * Box 2, **nozzle**: across the brass guide nozzle. Press ESC to skip.

4. Run:

   ```bash
   python coilcv.py assess --videos my_videos --setup my_setup.csv --out results/my_machine
   ```

   Output:
   * `results/my_machine/report.md`: summary, per-video quality, process check, recommendations;
   * `summary.csv`;
   * `defects_across_videos.csv`;
   * per-video folders with the wire track (CSV and plot), events and system parameters.

### Recording tips

* Lock focus and exposure.
* Use 60 fps.
* Use a dark matte background behind the free wire span.
* Use diffuse light at about 90° to the camera. Glare on copper is the main noise source.
* Record a few seconds before the spindle starts. The tracker builds its background from the whole video.

## What the program measures

| method | module | needs |
|---|---|---|
| Wire tracker: wire position, tilt, lag behind the nozzle, layers, displacement events | `src/tracking/wire_tracker.py` | front view, ≥ 2 px per wire |
| Process check: spindle rpm from the per-revolution wobble spectrum, pitch, turns per layer | `src/analysis/process_check.py` | wire track |
| Gap between turns, thesis eq. (10)–(47) (Sun et al. 2023) | `src/vision/gap_detection.py` | profile view, ≥ 10 px per wire |
| System parameters, thesis eq. (48)–(67) | `src/utils/system_params.py` | slot width in px and mm |
| Synthetic winding videos and profiles with ground truth | `src/synthetic/` | — |

Equation-to-code map: [docs/thesis_equation_map.md](docs/thesis_equation_map.md).
How the code is organised, level by level: [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md).

![Program levels](docs/figures/fig2_program_levels_en.png)

### Validation on synthetic data

`python coilcv.py evaluate` renders videos for a grid of pixel scales, blur and glare, then compares the results with ground truth:

* Wire tracker: position RMSE 4 µm at 2 px per wire and 1 µm at 10 px per wire. No false events. Blur and glare have little effect.
* Thesis gap method: correct only at ≥ 10 px per wire. At 8 px it reports false defects; at ≤ 4 px it fails. This is where the "≥ 10 px per wire" target in the report comes from.

## Other commands

```bash
python coilcv.py simulate --out data/synthetic/my_case --k 0.02 --stall 6 1.2 --gap 9 0.08
python coilcv.py params                       # thesis system parameters for the design scenarios
python -m src.vision.gap_detection --help     # thesis gap method on a single profile image
```

## Author's results

`results/experiments/` holds the assessment of the author's lab recordings (iPhone 15, 4K 60 fps, 15 cm, wire 0.2 mm, slot 11.1 mm): [report](results/experiments/report.md), [data guide](results/experiments/DATA_GUIDE.md), simplified lab log [data/public/lab_test_log.csv](data/public/lab_test_log.csv). The raw videos are not in the repository.

They were made with OpenCV 4.6 and reproduce exactly with it; with OpenCV 5 the main finding is the same and some numbers shift slightly (HDR colour decoding). Details: [Reproducing these results](results/experiments/DATA_GUIDE.md#reproducing-these-results-opencv-version).

## Repository layout

```text
coilcv.py               command-line entry point
src/tracking/           wire tracker (displacement)
src/analysis/           process check, setup assessment and report
src/vision/             thesis gap method, eq. (10)-(47)
src/synthetic/          simulator and validation
src/utils/              system parameters, eq. (48)-(67)
src/data/               lab log standardisation (author's data pipeline, docs/README_uk_pipeline.md)
templates/              setup table template
examples/demo/          demo video and setup table
results/experiments/          author's results
tests/                  pytest
```

Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests`.
