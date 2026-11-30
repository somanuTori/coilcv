"""coilcv on the Raspberry Pi: live wire / nozzle detection, lag defect, screen, log and speed control.

    camera / video -> fixed ROI -> YOLO (NCNN) -> wire x, nozzle x -> lag -> deviation from the layer median
        -> screen  live frame with boxes, lag, OK / DEFECT status, speed factor
        -> log     frames.csv (every processed frame), events.csv (every defect), summary.json
        -> control speed factor for the spindle and the nozzle traverse

The defect rule is the one of coilcv and of the evaluation (edge/04_evaluate.py), made causal:
  * plausibility filter: a wire detection more than JUMP_MM from the median of the last FILTER_S is dropped
  * winding layer: the nozzle moves in one direction (slope of nozzle x over DIR_WIN_S above DIR_MIN_PX_S);
    a reversal starts a new layer, a standing nozzle is IDLE (no defect check); while the nozzle slows down
    for the reversal (speed over TURN_WIN_S below TURN_FRAC of the layer speed) it is TURN: the lag changes
    there by itself and is not checked
  * lag = wire x - nozzle x; deviation = lag - median lag of the current layer so far (after WARMUP_S)
  * |deviation| > LAG_MM (0.5 mm, coilcv THRESHOLDS_MM["lag"]) on frames with gaps <= MIN_GAP_S
    for >= MIN_EVENT_S -> DEFECT; it ends after MIN_GAP_S without a flagged frame.

Speed control: on DEFECT the factor ramps down to --slow (default 0.5), after the defect ends it stays for
HOLD_S and ramps back to 1.0. The same factor goes to the spindle and to the traverse, so the wire pitch
(traverse speed / spindle speed) does not change. The factor is never above 1.0: the controller only slows
the machine relative to its program. Default is DryRun (log only); a real output only with --control.

Run (see edge/pi/README.md):
    python3 pi_runtime.py --video demo/T02_roi.mp4 --config demo/demo.json --save-video out.mp4
    python3 pi_runtime.py --camera 0 --roi 600 400 920 700 --k 0.0105 --show
    python3 pi_runtime.py --picamera --roi ... --k ... --control file:/run/coilcv/speed.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ncnn_detector import Detector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

LAG_MM = 0.5            # coilcv THRESHOLDS_MM["lag"]
JUMP_MM = 0.6           # coilcv THRESHOLDS_MM["jump"]: plausibility filter
FILTER_S = 0.5          # window of the plausibility filter
MIN_EVENT_S = 0.3       # coilcv: a defect lasts at least this long
MIN_GAP_S = 0.3         # coilcv: flagged frames closer than this belong to one defect
WARMUP_S = 1.0          # layer time before its median lag is trusted
DIR_WIN_S = 1.0         # window for the nozzle direction
DIR_MIN_PX_S = 3.0      # nozzle speed below this: not winding (IDLE)
TURN_WIN_S = 0.25       # window for the current nozzle speed
TURN_FRAC = 0.5         # current speed below this part of the layer speed: TURN (reversal), no check
HOLD_S = 1.0            # speed stays low this long after a defect ends
RAMP_DOWN_PER_S = 2.0   # factor change per second when slowing down
RAMP_UP_PER_S = 0.25    # and when going back to normal


# ------------------------------------------------------------------ frame sources

class VideoSource:
    """A recording replayed like a camera: with realtime=True frames that arrive while the detector is busy
    are skipped (as a live camera would drop them); otherwise every frame is processed."""

    def __init__(self, path: str, realtime: bool = True):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.realtime, self.i, self.t0 = realtime, -1, None

    def read(self):
        if self.realtime:
            if self.t0 is None:
                self.t0 = time.perf_counter()
            target = int((time.perf_counter() - self.t0) * self.fps)
            while self.i < target - 1:                       # skip the frames missed while busy
                if not self.cap.grab():
                    return None
                self.i += 1
        ok, f = self.cap.read()
        if not ok:
            return None
        self.i += 1
        return self.i / self.fps, self.i, f

    def close(self):
        self.cap.release()


class CameraSource:
    """USB / V4L2 camera through OpenCV."""

    def __init__(self, index: int, width: int | None, height: int | None):
        self.cap = cv2.VideoCapture(index)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise SystemExit(f"camera {index} not found")
        self.t0, self.i = time.perf_counter(), -1

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            return None
        self.i += 1
        return time.perf_counter() - self.t0, self.i, f

    def close(self):
        self.cap.release()


class PiCameraSource:
    """Raspberry Pi camera (CSI) through picamera2 (apt install python3-picamera2; venv with
    --system-site-packages)."""

    def __init__(self, width: int | None, height: int | None):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(main={"size": (width or 1280, height or 720), "format": "RGB888"})
        self.cam.configure(cfg)
        self.cam.start()
        self.t0, self.i = time.perf_counter(), -1

    def read(self):
        f = self.cam.capture_array()                          # RGB888 of picamera2 = BGR byte order
        self.i += 1
        return time.perf_counter() - self.t0, self.i, f

    def close(self):
        self.cam.stop()


# ------------------------------------------------------------------ speed control

class DryRun:
    """Default: the factor is only logged and shown; the machine is not touched."""
    name = "dry-run"

    def set(self, factor: float, t: float, reason: str) -> None:
        pass


class FileController:
    """Writes the speed factor to a small JSON file (atomic replace) for the motor-control program on the same
    Pi to read: {"t", "factor", "spindle_factor", "traverse_factor", "reason"}. Enabled only by --control."""
    name = "file"

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def set(self, factor: float, t: float, reason: str) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"t": round(t, 3), "factor": round(factor, 3), "spindle_factor": round(factor, 3),
                                   "traverse_factor": round(factor, 3), "reason": reason}))
        os.replace(tmp, self.path)


@dataclass
class SpeedController:
    out: object
    slow: float = 0.5
    factor: float = 1.0
    last_t: float | None = None
    clear_t: float | None = None
    sent: float = 1.0

    def update(self, t: float, defect: bool) -> float:
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        if defect:
            self.clear_t = None
            target, reason = self.slow, "defect"
        else:
            if self.clear_t is None:
                self.clear_t = t
            target, reason = (self.slow, "hold") if t - self.clear_t < HOLD_S and self.factor < 1.0 else (1.0, "normal")
        if target < self.factor:
            self.factor = max(target, self.factor - RAMP_DOWN_PER_S * dt)
        else:
            self.factor = min(target, self.factor + RAMP_UP_PER_S * dt)
        self.factor = float(min(1.0, max(self.slow, self.factor)))  # never above the program speed
        if abs(self.factor - self.sent) >= 0.01 or (self.factor == 1.0 and self.sent != 1.0):
            self.out.set(self.factor, t, reason)
            self.sent = self.factor
        return self.factor


# ------------------------------------------------------------------ lag rule (causal)

@dataclass
class LagMonitor:
    k: float                                     # mm per px of the ROI
    wire_hist: deque = field(default_factory=deque)
    noz_hist: deque = field(default_factory=deque)
    layer: int = 0
    direction: int = 0
    layer_t0: float = 0.0
    layer_lags: list = field(default_factory=list)
    layer_speeds: list = field(default_factory=list)
    speed: float = 0.0                           # nozzle speed over DIR_WIN_S, px/s
    speed_now: float = 0.0                       # and over TURN_WIN_S
    group: list | None = None                    # [first_t, last_t, max_dev_mm] of flagged frames
    active: bool = False
    events: list = field(default_factory=list)

    def _direction(self, t: float, nozzle_x: float | None) -> int:
        if nozzle_x is not None:
            self.noz_hist.append((t, nozzle_x))
        while self.noz_hist and t - self.noz_hist[0][0] > DIR_WIN_S:
            self.noz_hist.popleft()
        if len(self.noz_hist) < 4 or self.noz_hist[-1][0] - self.noz_hist[0][0] < 0.5 * DIR_WIN_S:
            return self.direction
        tt, xx = np.array(self.noz_hist).T
        slope = np.polyfit(tt - tt[0], xx, 1)[0]
        near = tt >= t - TURN_WIN_S
        self.speed = abs(float(slope))
        self.speed_now = abs(float(np.polyfit(tt[near] - tt[0], xx[near], 1)[0])) if near.sum() >= 3 else self.speed
        return 0 if abs(slope) < DIR_MIN_PX_S else int(np.sign(slope))

    def plausible(self, t: float, wire_x: float | None) -> float | None:
        if wire_x is not None:
            self.wire_hist.append((t, wire_x))
        while self.wire_hist and t - self.wire_hist[0][0] > FILTER_S:
            self.wire_hist.popleft()
        if wire_x is None:
            return None
        if len(self.wire_hist) >= 3:
            med = float(np.median([x for _, x in self.wire_hist]))
            if abs(wire_x - med) > JUMP_MM / self.k:
                return None
        return wire_x

    def update(self, t: float, wire_x: float | None, nozzle_x: float | None) -> dict:
        d = self._direction(t, nozzle_x)
        if d != self.direction:
            if d != 0:                               # reversal or start: a new winding layer
                self.layer += 1
                self.layer_t0, self.layer_lags, self.layer_speeds = t, [], []
            self.direction = d
        w = self.plausible(t, wire_x)
        lag = (w - nozzle_x) if (w is not None and nozzle_x is not None) else None
        dev_mm, status = None, "IDLE"
        if self.direction != 0:
            status = "WARMUP"
            warm = t - self.layer_t0 >= WARMUP_S
            turning = warm and len(self.layer_speeds) >= 5 and \
                self.speed_now < TURN_FRAC * float(np.median(self.layer_speeds))
            if not turning:
                self.layer_speeds.append(self.speed)
                if lag is not None:
                    self.layer_lags.append(lag)
            if turning:
                status = "TURN"
            elif warm and len(self.layer_lags) >= 5:
                status = "OK"
                if lag is not None:
                    dev_mm = (lag - float(np.median(self.layer_lags))) * self.k
        flagged = dev_mm is not None and abs(dev_mm) > LAG_MM
        if flagged:
            if self.group is None or t - self.group[1] > MIN_GAP_S:
                if self.active:
                    self._close()
                self.group = [t, t, abs(dev_mm)]
            else:
                self.group[1], self.group[2] = t, max(self.group[2], abs(dev_mm))
            if not self.active and self.group[1] - self.group[0] >= MIN_EVENT_S:
                self.active = True
        elif self.group is not None and t - self.group[1] > MIN_GAP_S:
            if self.active:
                self._close()
            self.group = None
        if self.active:
            status = "DEFECT"
        return {"lag_px": lag, "dev_mm": dev_mm, "status": status, "layer": self.layer, "direction": self.direction,
                "wire_ok": w is not None}

    def _close(self):
        g0, g1, mx = self.group
        self.events.append({"t_start_s": round(g0, 2), "t_end_s": round(g1, 2), "duration_s": round(g1 - g0, 2),
                            "max_dev_mm": round(float(mx), 3), "layer": int(self.layer)})
        self.active = False

    def finish(self):
        if self.active:
            self._close()


# ------------------------------------------------------------------ screen

COLORS = {"OK": (60, 180, 60), "WARMUP": (0, 200, 255), "TURN": (200, 160, 0), "IDLE": (160, 160, 160),
          "DEFECT": (40, 40, 230)}


def overlay(roi: np.ndarray, det: dict, st: dict, factor: float, fps: float, scale: int = 2) -> np.ndarray:
    img = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for name, col in (("wire", (255, 200, 0)), ("nozzle", (0, 220, 255))):
        b = det[name]
        if b is not None:
            p0 = (int((b.x - b.w / 2) * scale), int((b.y - b.h / 2) * scale))
            p1 = (int((b.x + b.w / 2) * scale), int((b.y + b.h / 2) * scale))
            cv2.rectangle(img, p0, p1, col, 1)
            cv2.putText(img, f"{name} {b.conf:.2f}", (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    bar = np.zeros((70, img.shape[1], 3), np.uint8)
    s = st["status"]
    cv2.putText(bar, s, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[s], 2)
    dev = "-" if st["dev_mm"] is None else f"{st['dev_mm']:+.2f} mm"
    cv2.putText(bar, f"lag dev {dev}  layer {st['layer']}", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    cv2.putText(bar, f"speed x{factor:.2f}  {fps:4.1f} fps", (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1)
    return np.vstack([bar, img])


# ------------------------------------------------------------------ main loop

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="replay a recording through the same loop (demo without a camera)")
    src.add_argument("--camera", type=int, help="USB / V4L2 camera index")
    src.add_argument("--picamera", action="store_true", help="Raspberry Pi camera (picamera2)")
    ap.add_argument("--config", help="JSON with k_mm_per_px and roi (written by edge/06_demo_clip.py)")
    ap.add_argument("--k", type=float, help="mm per px of the ROI (calibration of the camera position)")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="ROI in frame px (default: all)")
    ap.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), help="camera resolution")
    ap.add_argument("--model", default="yolo11n_wire_224", help="folder in edge/pi/models (step 5b: input 224)")
    ap.add_argument("--threads", type=int, default=3, help="NCNN threads; 1 core stays free for motor control")
    ap.add_argument("--slow", type=float, default=0.5, help="speed factor on a defect (0 < slow <= 1)")
    ap.add_argument("--control", default="dry-run", help="dry-run (default) or file:PATH")
    ap.add_argument("--every-frame", action="store_true", help="video: process every frame, not in real time")
    ap.add_argument("--show", action="store_true", help="window on the Pi screen (needs opencv with GUI)")
    ap.add_argument("--save-video", help="write the screen to this MP4")
    ap.add_argument("--out", type=Path, help="log folder (default results/edge/runtime/<time>)")
    ap.add_argument("--max-s", type=float, help="stop after this many seconds")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text()) if a.config else {}
    k = a.k or cfg.get("k_mm_per_px")
    if not k:
        raise SystemExit("--k (mm per px) or --config is required: the 0.5 mm lag threshold needs the scale")
    roi = a.roi or cfg.get("roi")
    if not 0 < a.slow <= 1:
        raise SystemExit("--slow must be in (0, 1]: the controller only lowers the speed")
    if a.control == "dry-run":
        out_ctl = DryRun()
    elif a.control.startswith("file:"):
        out_ctl = FileController(a.control[5:])
    else:
        raise SystemExit("--control: dry-run or file:PATH")

    source = (VideoSource(a.video, realtime=not a.every_frame) if a.video else
              CameraSource(a.camera, *(a.size or (None, None))) if a.camera is not None else
              PiCameraSource(*(a.size or (None, None))))
    det = Detector(HERE / "models" / a.model, threads=a.threads)
    mon, ctl = LagMonitor(k), SpeedController(out_ctl, slow=a.slow)
    out = a.out or ROOT / "results" / "edge" / "runtime" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    fcsv = open(out / "frames.csv", "w", newline="")
    log = csv.writer(fcsv)
    log.writerow(["time_s", "frame", "wire_x", "wire_conf", "wire_ok", "nozzle_x", "nozzle_conf", "lag_px", "dev_mm",
                  "direction", "layer", "status", "speed_factor", "infer_ms"])
    writer, window = None, a.show
    print(f"model {a.model} (input {det.imgsz}), {a.threads} threads, k {k} mm/px, control {out_ctl.name}, log {out}")

    n, t_start, last_flush, fps_ema, prev_status = 0, time.perf_counter(), time.perf_counter(), 0.0, None
    try:
        while True:
            r = source.read()
            if r is None:
                break
            t, i, frame = r
            if a.max_s and t > a.max_s:
                break
            roi_img = np.ascontiguousarray(frame[roi[1]:roi[3], roi[0]:roi[2]]) if roi else frame
            t0 = time.perf_counter()
            d = det(roi_img)
            ms = (time.perf_counter() - t0) * 1000
            wx = d["wire"].x if d["wire"] else None
            nx = d["nozzle"].x if d["nozzle"] else None
            st = mon.update(t, wx, nx)
            f = ctl.update(t, st["status"] == "DEFECT")
            fps_ema = 1000 / ms if fps_ema == 0 else 0.9 * fps_ema + 0.1 * 1000 / ms
            log.writerow([round(t, 3), i, None if wx is None else round(wx + (roi[0] if roi else 0), 2),
                          None if d["wire"] is None else round(d["wire"].conf, 3), int(st["wire_ok"]),
                          None if nx is None else round(nx + (roi[0] if roi else 0), 2),
                          None if d["nozzle"] is None else round(d["nozzle"].conf, 3),
                          None if st["lag_px"] is None else round(st["lag_px"], 2),
                          None if st["dev_mm"] is None else round(st["dev_mm"], 3),
                          st["direction"], st["layer"], st["status"], round(f, 3), round(ms, 1)])
            if st["status"] != prev_status and (st["status"] == "DEFECT" or prev_status == "DEFECT"):
                print(f"{t:7.2f} s  {st['status']:6s}  layer {st['layer']}  speed x{f:.2f}")
            prev_status = st["status"]
            if window or a.save_video:
                img = overlay(roi_img, d, st, f, fps_ema)
                if a.save_video:
                    if writer is None:
                        fps_out = source.fps if (a.video and a.every_frame) else max(1.0, round(fps_ema))
                        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_out,
                                                 (img.shape[1], img.shape[0]))
                    writer.write(img)
                if window:
                    try:
                        cv2.imshow("coilcv", img)
                        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                            break
                    except cv2.error:
                        print("no GUI in this OpenCV build (opencv-python-headless): --show is off")
                        window = False
            n += 1
            if time.perf_counter() - last_flush > 1.0:
                fcsv.flush()
                last_flush = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        mon.finish()
        if ctl.sent != 1.0:                                     # leave the machine at its program speed
            ctl.out.set(1.0, ctl.last_t or 0.0, "stop")
        source.close()
        fcsv.close()
        if writer is not None:
            writer.release()
        if window:
            cv2.destroyAllWindows()
    wall = time.perf_counter() - t_start
    with open(out / "events.csv", "w", newline="") as fe:
        w = csv.DictWriter(fe, fieldnames=["t_start_s", "t_end_s", "duration_s", "max_dev_mm", "layer"])
        w.writeheader()
        w.writerows(mon.events)
    summary = {"model": a.model, "imgsz": det.imgsz, "threads": a.threads, "k_mm_per_px": k, "roi": roi,
               "control": out_ctl.name, "slow": a.slow, "frames_processed": n, "wall_s": round(wall, 1),
               "processed_fps": round(n / wall, 1) if wall else None, "events": mon.events}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{n} frames in {wall:.1f} s ({summary['processed_fps']} fps processed), {len(mon.events)} defect(s):")
    for e in mon.events:
        print(f"  {e['t_start_s']:.2f}-{e['t_end_s']:.2f} s, max deviation {e['max_dev_mm']:.2f} mm, layer {e['layer']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
