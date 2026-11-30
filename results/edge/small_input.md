# Step 5b. Smaller input: accuracy on T02_15cm_003 and speed on the Pi

Board: Raspberry Pi Compute Module 4 Rev 1.1. Model yolo11n trained at 320; NCNN export at each size; accuracy with the plausibility filter and the lag rule of step 4 (coilcv: 1 event, 31.3-32.9 s, 16 px). 192 is not exported: the nozzle is lost.

| imgsz | area_vs_320 | fps_pi_3thr | fps_pi_4thr | wire_found_% | nozzle_found_% | wire_err_median_mm | matched | false_events | list |
|---|---|---|---|---|---|---|---|---|---|
| 320 | 1.0 | 6.2 | 7.0 | 89.7 | 100.0 | 0.049 | 1 | 0 | 31.6-32.9s (15px) |
| 256 | 0.64 | 9.4 | 10.3 | 84.6 | 100.0 | 0.064 | 1 | 0 | 31.6-32.9s (14px) |
| 224 | 0.49 | 12.1 | 13.6 | 89.0 | 93.7 | 0.064 | 1 | 0 | 31.4-32.9s (14px) |
| 192 | 0.36 | - | - | 97.3 | 0.0 | 0.086 | 0 | 0 | - |

Choice: input **224**, the largest size with the defect found, no false events and >= 10 fps at 3 threads (12.1 fps, 13.6 fps at 4).
