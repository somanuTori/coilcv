# YOLO on Raspberry Pi: plan (developed on branch `feature/yolo-edge`, merged into master for v1.1-thesis)

Goal: show that the data collected by coilcv can train a compact detector that runs on the
machine's controller board (Raspberry Pi Compute Module 4, 4 GB), detects the wire and the nozzle,
turns their lag into a displacement-defect signal, shows it on screen, logs it and tells the
motor control to slow down. Compared against the classical coilcv tracker.
Thesis scope: 1-2 pages in chapter 4 + a short conclusion. The thesis version stays frozen at tag `v1.0-thesis`.

## Target hardware (fixed)

| item | value |
|---|---|
| board | Raspberry Pi Compute Module 4 Rev 1.1, 4 GB LPDDR4 (the same board drives the winding motors). First planned as a Pi 4 Model B: same BCM2711 SoC, so the estimates of step 1 apply to both |
| OS | Raspberry Pi OS (Debian 12 Bookworm) with a 32-bit armhf userland on a 64-bit kernel, as installed on the module |
| CPU | 4x Cortex-A72 @ 1.5 GHz (CM4), ARMv8 NEON; no usable GPU/NPU for inference |
| RAM budget for the model | <= 1 GB (OS, camera, motor control and the logger take the rest) |
| CPU budget | <= 3 of 4 cores for inference; 1 core stays free for motor control |
| needed rate | lag events last 1-4 s -> >= 10 fps on the ROI is enough to catch them; >= 25 fps is the goal (5 frames per revolution at 300 rpm, eq. (62)) |

## Pipeline (`edge/`, one script per step)

```
edge/
  01_select_model.py   candidates -> params, GFLOPs, weight MB, est. RAM / FPS on Pi 4 -> fits? -> choice + why
  02_make_dataset.py   lab videos + coilcv tracks -> YOLO dataset (auto labels) + synthetic frames with exact labels
  03_train.py          fine-tune the chosen model (quick: tens of epochs, imgsz 320, Mac M4 Pro / MPS)
  04_evaluate.py       mAP, wire centre error vs coilcv (px, mm), lag defect found vs coilcv events
  05_export_bench.py   export ONNX / NCNN (+ int8 option); latency on Mac CPU; pi_bench mode on the board
  05b_small_input.py   same model exported at a smaller input (256 / 224): accuracy on T02 + fps on the board
  05c_int8.py          int8 quantisation (NCNN tools, mixed precision): accuracy on T02 + fps on the board
  06_demo_clip.py      demo clip of T02 for the Pi runtime (edge/pi/pi_runtime.py) + check of a run vs coilcv
  07_thesis_figures.py thesis figures of the YOLO section (Ukrainian labels)
  06_pi_runtime.py     on the Pi: camera -> ROI -> YOLO -> lag -> screen overlay + CSV log + speed command
results/edge/          tables + figures for the thesis
```

### Step 1. Model selection (`01_select_model.py`)
* Candidates: YOLOv5n, YOLOv8n, YOLO11n, YOLO11s. Baseline: the classical coilcv tracker (0 parameters).
* Read from each model (`model.info()`): parameters, GFLOPs at 640 and 320, weight size in MB.
* Estimate for the Pi 4:
  * RAM ~ runtime overhead + weights + activations at the chosen image size;
  * FPS ~ effective Pi 4 throughput (GFLOP/s for NCNN on 3 threads, calibrated from public Pi 4 benchmarks) / GFLOPs;
  * after step 5 the estimate is replaced by the measured FPS on the board.
* Rule: a model fits if RAM <= 1 GB and FPS(imgsz 320) >= 10. Choose the smallest model that fits;
  keep one larger model only as an accuracy reference.
* Output: `results/edge/model_selection.csv`, a figure GFLOPs vs FPS with the 10 / 25 fps lines.

### Step 2. Dataset (`02_make_dataset.py`), no hand labelling
* Classes: `wire` (the contact point, box about 3 wire widths) and `nozzle`.
* Lab frames: coilcv already stores the wire x and nozzle x for every frame, so the boxes are generated.
  Take every N-th frame. Split by video so the test video is never seen:
  train T06_15cm_001, val T07_15cm_001, test T02_15cm_003.
* Synthetic frames: `coilcv simulate` gives exact labels, stall defects included, and adds other k and lighting.
* Check: a contact sheet of ~30 random labelled frames; frames where coilcv lost the wire are dropped.
* Defect = lag between the `wire` and `nozzle` boxes, the same rule as coilcv (`flag_wire_vs_nozzle`):
  the detector replaces the measurement, not the decision logic.

### Step 3. Quick training (`03_train.py`)
* COCO-pretrained weights, fine-tune; defaults: imgsz 320, 30 epochs, batch 16, standard augmentations.
* To decide in chat before the run: imgsz (320 / 416), epochs, frozen backbone (yes/no), mosaic (on/off),
  share of synthetic frames.

### Step 4. Evaluation (`04_evaluate.py`)
* mAP50 and mAP50-95 per class on the test video.
* Wire centre error vs the coilcv track: median and p95, in px and mm (k from the setup table).
* Defect check: does the YOLO lag signal find the systematic layer-2 defect at slot position 0.86
  (31-33 s in T02_15cm_003) and the synthetic stalls?

### Step 5. Export and benchmark (`05_export_bench.py`)
* Export ONNX and NCNN (NCNN is the fastest CPU runtime on the Pi 4); optional int8.
* On the Mac: latency on CPU with 3 threads. On the Pi: `--pi` mode measures FPS, RAM (RSS) and CPU load
  on the real board, with and without int8.
* Final table: model | params | MB | RAM on Pi | FPS on Pi | mAP50 | wire error, mm | defect found.

### Step 6. Pi runtime (`edge/pi/pi_runtime.py`, demo clip and check: `06_demo_clip.py`)
```
camera (Pi camera / USB) -> fixed ROI -> YOLO (NCNN) -> wire x, nozzle x -> lag, lag deviation in layer
   -> screen: live frame with boxes, lag value, OK / DEFECT status
   -> log:    CSV per frame (time, wire x, nozzle x, lag, status) + events CSV
   -> control: speed factor for the spindle and the nozzle traverse (e.g. 1.0 normal, 0.5 on defect, ramp back)
```
* The control output is an interface (`SpeedController`) with two implementations: `DryRun` (log only, the default)
  and the real one that talks to the existing motor-control code on the same Pi. It only lowers speed,
  never raises it above the program value, and falls back to normal after the defect clears.
* Demo without the camera: `--video` replays a lab recording through the same loop.

## Thesis addition (chapter 4, ~1.5 pages)
* Section 4.x "Компактна нейромережева модель для Raspberry Pi 4": selection table, dataset, training,
  results table (YOLO vs classical tracker), one figure, measured FPS on the board.
* Conclusion: is YOLO-n a viable replacement or complement for the classical tracker on the Pi 4, and at what fps.

## Risks and limits
* 2 px per wire on the current recordings: the detector is limited by the same optics; the thesis says so.
* Auto labels inherit tracker errors; the held-out video and the synthetic ground truth control this.
* Ultralytics is AGPL-3.0: fine for this open repository; noted in the README.
* Motor control: dry-run by default; a real speed change is enabled by an explicit flag only.

## Status (2026-11-30)

| step | result |
|---|---|
| 1 selection | all nano models fit the Pi 4 (est. 14-19 fps at 320, ~110 MB); yolo26n first by estimated speed, yolo11n as reference |
| 2 dataset | 1924 images, auto labels from coilcv + synthetic; lab frames read in the coilcv orientation |
| 3 training, baseline | train T06 only, default colour augmentation: on the unseen lab video T02 the wire is found in 20 % (yolo26n) / 72 % (yolo11n) of frames, the defect is missed (`results/edge/baseline_T06only/`) |
| 3 training, final | train T06 + first 75 % of T07, stronger colour augmentation, val last 25 % of T07 + synthetic |
| 4 evaluation | **yolo11n + plausibility filter**: wire in 90 % of T02 frames, median error 0.05 mm vs coilcv, the layer-2 defect found (31.6-32.9 s, coilcv 31.3-32.9 s), 0 false events; synthetic test equal to coilcv. yolo11n replaces yolo26n as the model for the Pi (both fit; yolo26n has large outliers on T02) |
| 5 export + bench | NCNN export, same answers as PyTorch (wire dx <= 0.15 px). Measured on the CM4: yolo11n **6.1 fps** at 3 threads (7.0 fps at 4), RSS 143 MB, wire found in 95 % of the bench frames; yolo26n 6.6 / 7.7 fps, wire found in 60 %. The estimate of step 1 (17 fps) is ~3x too optimistic and the 10 fps minimum is not reached; RAM is far inside the budget, no throttling (54 C max). Likely causes: 32-bit userland (no AArch64 NEON kernels in NCNN) and the Pi 5 / Pi 4 ratio used for the estimate (`results/edge/bench_summary.md`) |
| 5b smaller input | same yolo11n (trained at 320), NCNN export at 256 / 224: on the CM4 9.4 / **12.1 fps** at 3 threads (10.3 / 13.6 at 4) vs 6.2 at 320; on T02 the defect is still found with 0 false events, wire in 85 / 89 % of frames, median error 0.064 mm. 192 loses the nozzle. **Input 224 is used on the Pi** (`edge/05b_small_input.py`, `results/edge/small_input.md`). |
| 5c int8 | ncnn2int8 with KL calibration (300 train images), Detect head in fp32: on the CM4 only ~1.2x faster than fp32 at the same input (224: 14.3 vs 12.1 fps at 3 threads; 256: 11.2 vs 9.4) and less accurate (wire found 73-76 % instead of 85-89 %, at 224 the nozzle is lost; fully int8 gives 3-8 false lag events). **Not used: the Pi keeps yolo11n, input 224, fp32** (`edge/05c_int8.py`, `results/edge/int8.md`) |
| 6 runtime | `edge/pi/pi_runtime.py` on the CM4, T02 replayed in real time as a camera: **11.6 fps** processed (8.9 with the screen recorded), the layer-3 defect raised 0.5 s after the coilcv start (31.45-33.18 s vs 31.3-32.9 s), 0 false defects; speed factor 1.0 -> 0.5 within 0.2 s, held to 34.5 s, back to 1.0 at 36.4 s, written by the file controller. Causal lag rule with a reversal guard (TURN): without it every nozzle reversal gave a false defect. Camera not tested (none connected) (`results/edge/runtime/`) |
