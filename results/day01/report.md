# Coil winding camera setup assessment

## Summary

| video | resolution | fps | k, mm/px | px per wire | frames/rev | wire tracked | rpm video / log | defects | gap method |
|---|---|---|---|---|---|---|---|---|---|
| D01_T02_15cm_003 | 530x1230 | 60 | 0.0977 | 2.0 | 12.0 | 100% | 300 / 300.0 | 1 | not applicable (front view, 2.0 px/wire < 10) |
| D01_T06_15cm_001 | 2160x3840 | 60 | 0.1141 | 1.8 | 24.0 | 100% | 150 / 150.0 | 2 | not applicable (front view, 1.8 px/wire < 10) |
| D01_T07_15cm_001 | 2160x3840 | 60 | 0.1159 | 1.7 | 24.0 | 100% | 139 / 150.0 | 1 | not applicable (front view, 1.7 px/wire < 10) |

Targets: >= 10 px per wire for gap measurement (thesis eq. 52-53, confirmed on synthetic data), >= 2 px per wire for wire tracking, >= 3 frames per revolution (eq. 66).

## Wire displacement defects across videos

| winding layer | position in slot (0 = left flange, 1 = right) | videos | systematic |
|---|---|---|---|
| 2 | 0.86 | D01_T02_15cm_003, D01_T06_15cm_001, D01_T07_15cm_001 | yes |
| 1 | 0.30 | D01_T06_15cm_001 | no |

## D01_T02_15cm_003

![track](D01_T02_15cm_003/wire_track_D01_T02_15cm_003.png)

| quantity | value |
|---|---|
| pixel scale k | 0.0977 mm/px (slot 11.1 mm = 113.6 px) |
| pixels per wire N_D | 2.0 |
| centre jitter sigma_c | 21.04 px -> sigma_S = 2908 um, min detectable gap 8724 um |
| sharpness (Laplacian var.) | 124 |
| saturated coil pixels | 0.00 % |
| wire SNR | 14.5 |
| winding layers | 2 |
| defects | 1 - t=29.7-32.9s pos=0.85 lag=16px |
| flange turnaround events (not counted) | 0 |

Process check against the log:

| quantity | video | log | method | diff_% |
|---|---|---|---|---|
| spindle speed, rpm | 300 | 300 | wobble spectrum (search ±40% around log value) | 0 |
| spindle speed, rpm (blind search) | 165.789 | 300 | wobble spectrum 0.5-15 Hz | -44.737 |
| spindle speed, rpm (from traverse) | 311.204 | 300 | v[px/s] x (slot_mm/slot_px) / d_D x 60 | 3.735 |
| winding layers | 2 | 2 | full traverses flange to flange | 0 |
| traverse speed, px/s | 10.623 | - | straight-line fit per layer | - |
| pitch, px/turn | 2.125 | - | v / f_rev | - |
| turns per layer | 53.502 | 55.5 | slot width / pitch | -3.6 |
| k from pitch, mm/px | 0.094 | - | d_D / pitch (tight winding) | - |
| slot width, mm | 10.7 | 11.1 | slot px x k_pitch | -3.6 |

**Recommendations**

- Increase magnification x4.9 (k 0.098 -> 0.020 mm/px, slot should span ~555 px) to measure gaps between turns (needs >= 10 px per wire). With the same lens: distance ~3.1 cm instead of 15 cm (check the minimum focus distance), or a 5x tele/macro lens.
- Front view: gaps can only be inferred from wire motion. For direct gap measurement (thesis eq. 44-47) add a profile view - camera tangent to the layer edge, matte background plate behind the coil, light at ~90 deg to the camera (thesis scheme 6).
- 1 wire displacement defect(s) detected - see events table; if repeated at the same place in other runs the cause is systematic (process, not camera).

## D01_T06_15cm_001

![track](D01_T06_15cm_001/wire_track_D01_T06_15cm_001.png)

| quantity | value |
|---|---|
| pixel scale k | 0.1141 mm/px (slot 11.1 mm = 97.3 px) |
| pixels per wire N_D | 1.8 |
| centre jitter sigma_c | 21.23 px -> sigma_S = 3426 um, min detectable gap 10278 um |
| sharpness (Laplacian var.) | 38 |
| saturated coil pixels | 0.00 % |
| wire SNR | 10.0 |
| winding layers | 2 |
| defects | 2 - t=18.1-19.2s pos=0.30 lag=2px; t=45.4-49.2s pos=0.85 lag=18px |
| flange turnaround events (not counted) | 1 |

Process check against the log:

| quantity | video | log | method | diff_% |
|---|---|---|---|---|
| spindle speed, rpm | 150 | 150 | wobble spectrum (search ±40% around log value) | 0 |
| spindle speed, rpm (blind search) | 93.75 | 150 | wobble spectrum 0.5-15 Hz | -37.5 |
| spindle speed, rpm (from traverse) | 158.017 | 150 | v[px/s] x (slot_mm/slot_px) / d_D x 60 | 5.345 |
| winding layers | 2 | 2 | full traverses flange to flange | 0 |
| traverse speed, px/s | 4.614 | - | straight-line fit per layer | - |
| pitch, px/turn | 1.845 | - | v / f_rev | - |
| turns per layer | 52.684 | 55.5 | slot width / pitch | -5.074 |
| k from pitch, mm/px | 0.108 | - | d_D / pitch (tight winding) | - |
| slot width, mm | 10.537 | 11.1 | slot px x k_pitch | -5.074 |

**Recommendations**

- Increase magnification x5.7 (k 0.114 -> 0.020 mm/px, slot should span ~555 px) to measure gaps between turns (needs >= 10 px per wire). With the same lens: distance ~2.6 cm instead of 15 cm (check the minimum focus distance), or a 6x tele/macro lens.
- Wire is 1.8 px wide - below the range validated on synthetic data for the tracker (>= 2 px); check the track plot, or magnify at least x1.1.
- Front view: gaps can only be inferred from wire motion. For direct gap measurement (thesis eq. 44-47) add a profile view - camera tangent to the layer edge, matte background plate behind the coil, light at ~90 deg to the camera (thesis scheme 6).
- 2 wire displacement defect(s) detected - see events table; if repeated at the same place in other runs the cause is systematic (process, not camera).

## D01_T07_15cm_001

![track](D01_T07_15cm_001/wire_track_D01_T07_15cm_001.png)

| quantity | value |
|---|---|
| pixel scale k | 0.1159 mm/px (slot 11.1 mm = 95.8 px) |
| pixels per wire N_D | 1.7 |
| centre jitter sigma_c | 26.10 px -> sigma_S = 4278 um, min detectable gap 12834 um |
| sharpness (Laplacian var.) | 128 |
| saturated coil pixels | 0.00 % |
| wire SNR | 14.6 |
| winding layers | 2 |
| defects | 1 - t=45.5-49.2s pos=0.87 lag=17px |
| flange turnaround events (not counted) | 1 |

Process check against the log:

| quantity | video | log | method | diff_% |
|---|---|---|---|---|
| spindle speed, rpm | 138.75 | 150 | wobble spectrum (search ±40% around log value) | -7.5 |
| spindle speed, rpm (blind search) | 288.75 | 150 | wobble spectrum 0.5-15 Hz | 92.5 |
| spindle speed, rpm (from traverse) | 162.018 | 150 | v[px/s] x (slot_mm/slot_px) / d_D x 60 | 8.012 |
| winding layers | 2 | 2 | full traverses flange to flange | 0 |
| traverse speed, px/s | 4.665 | - | straight-line fit per layer | - |
| pitch, px/turn | 2.017 | - | v / f_rev | - |
| turns per layer | 47.529 | 55.5 | slot width / pitch | -14.361 |
| k from pitch, mm/px | 0.099 | - | d_D / pitch (tight winding) | - |
| slot width, mm | 9.506 | 11.1 | slot px x k_pitch | -14.361 |

**Recommendations**

- Increase magnification x5.8 (k 0.116 -> 0.020 mm/px, slot should span ~555 px) to measure gaps between turns (needs >= 10 px per wire). With the same lens: distance ~2.6 cm instead of 15 cm (check the minimum focus distance), or a 6x tele/macro lens.
- Wire is 1.7 px wide - below the range validated on synthetic data for the tracker (>= 2 px); check the track plot, or magnify at least x1.2.
- Front view: gaps can only be inferred from wire motion. For direct gap measurement (thesis eq. 44-47) add a profile view - camera tangent to the layer edge, matte background plate behind the coil, light at ~90 deg to the camera (thesis scheme 6).
- 1 wire displacement defect(s) detected - see events table; if repeated at the same place in other runs the cause is systematic (process, not camera).
