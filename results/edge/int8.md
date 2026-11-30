# Step 5c. int8 NCNN models: accuracy on T02_15cm_003 and speed on the Pi

Board: Raspberry Pi Compute Module 4 Rev 1.1. NCNN detector of the Pi (fp32 vs int8), every frame of the unseen lab video, plausibility filter, lag rule of step 4 (coilcv: 1 event, 31.3-32.9 s, 16 px). int8: ncnn2int8 with KL calibration, the Detect head (last 25 convolutions) in fp32.

| model | imgsz | precision | bin_MB | fps_pi_3thr | fps_pi_4thr | wire_found_% | nozzle_found_% | wire_err_median_mm | matched | false_events | list |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11n_wire_256 | 256 | fp32 | 9.9 | 9.4 | 10.3 | 84.9 | 100.0 | 0.065 | 1 | 0 | 31.6-32.9s (14px) |
| yolo11n_wire_256_int8 | 256 | int8 (head fp32: 25) | 3.0 | 11.2 | 12.9 | 75.8 | 100.0 | 0.076 | 1 | 0 | 31.6-32.9s (14px) |
| yolo11n_wire_224 | 224 | fp32 | 9.9 | 12.1 | 13.7 | 88.7 | 94.3 | 0.064 | 1 | 0 | 31.4-32.9s (14px) |
| yolo11n_wire_224_int8 | 224 | int8 (head fp32: 25) | 3.0 | 14.3 | 16.4 | 73.0 | 0.3 | 0.054 | 0 | 0 | - |

Fully int8 (head too): at 320 8 false lag events, at 256 3, at 224 the nozzle is lost; at 320 int8 gave 7.6 fps vs 6.2 fp32.

Conclusion: on the Cortex-A72 int8 is only ~1.2x faster than fp32 at the same input and costs accuracy (wire found 73-76 % instead of 85-89 %). The smaller input gives more: 224 fp32 is faster than 256 int8 and finds the defect with no false events. **The Pi keeps yolo11n, input 224, fp32.**
