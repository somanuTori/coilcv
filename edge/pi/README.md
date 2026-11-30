# coilcv on the Raspberry Pi 4: benchmark

What runs on the board: `ncnn_detector.py` (NCNN inference of the wire / nozzle detector) and `pi_bench.py`
(speed, memory and accuracy check). The models are in `models/` (NCNN export of `edge/05_export_bench.py`, `*_256` / `*_224`: smaller input of `edge/05b_small_input.py`; the detector reads the input size from `metadata.yaml`),
the test frames in `bench_frames/` (60 ROI crops of the lab video T02_15cm_003, never used for training).

## 1. Prepare the Pi (once)

Tested on: Raspberry Pi **Compute Module 4** Rev 1.1, 4 GB (BCM2711, 4x Cortex-A72 1.5 GHz, the same SoC as the
Raspberry Pi 4 Model B), Raspberry Pi OS Bookworm **32-bit userland (armhf)** on a 64-bit kernel.

Check the userland with `dpkg --print-architecture`:
* `arm64`: the PyPI wheels install as below.
* `armhf` (32-bit, even if `uname -m` prints `aarch64`): pip takes the packages from piwheels, which need system
  BLAS libraries: `sudo apt install libopenblas0 libblas3 libatlas3-base`. NCNN is slower on a 32-bit userland,
  so the benchmark is a lower bound for this CPU.
* If `apt` fails on an unreachable Raspbian mirror, download the `.deb` from `http://archive.raspbian.org/raspbian/`
  (path = `apt-cache show <pkg>` `Filename:`), check it against the `SHA256:` of `apt-cache show`, `sudo dpkg -i`.

Use a heatsink or a fan: without cooling the Pi 4 throttles under a long load and the numbers drop.

```bash
sudo apt update && sudo apt install -y git python3-venv
git clone -b feature/yolo-edge https://github.com/somanuTori/coilcv.git
cd coilcv
python3 -m venv ~/coilcv-venv
~/coilcv-venv/bin/pip install -r edge/pi/requirements-pi.txt
```

## 2. Run the benchmark (about 2 minutes)

Close other programs (browser, desktop apps), then:

```bash
cd ~/coilcv
~/coilcv-venv/bin/python edge/pi/pi_bench.py
```

It prints one line per model and number of threads (1-4) and writes `results/edge/bench_pi.csv`.

## 3. Bring the result back

Either push it from the Pi:

```bash
git add results/edge/bench_pi.csv && git commit -m "edge: Pi 4 benchmark" && git push
```

or copy the file to the computer (`scp pi@<pi-address>:coilcv/results/edge/bench_pi.csv .`) and put it into
`results/edge/`. Then on the computer: `.venv-edge/bin/python edge/05_export_bench.py --report`.

# coilcv on the Raspberry Pi: runtime (step 6)

`pi_runtime.py` runs the detector live: camera (or a replayed recording) -> fixed ROI -> YOLO (NCNN, model
`yolo11n_wire_224`, 3 threads) -> wire and nozzle x -> lag -> deviation from the median lag of the current winding
layer -> OK / DEFECT, on the screen, in the log and as a speed factor for the motors.

* Defect rule: |lag deviation| > 0.5 mm for at least 0.3 s (coilcv rule, made causal). While the nozzle stands
  (IDLE) or slows down for a reversal (TURN) the lag is not checked: it changes there by itself.
* Speed: on DEFECT the factor ramps to `--slow` (default 0.5) for both the spindle and the traverse (the wire
  pitch stays the same), stays there 1 s after the defect and ramps back to 1.0. Never above 1.0.
* Control output: `dry-run` (default, log only) or `--control file:PATH`, a JSON file
  `{"t", "factor", "spindle_factor", "traverse_factor", "reason"}` that the motor-control program on the Pi reads.
* Log: `results/edge/runtime/<run>/frames.csv` (every processed frame), `events.csv`, `summary.json`.

## Demo without a camera

On the computer, write the demo clip (ROI of the unseen lab video T02_15cm_003) and copy it to the Pi:

```bash
.venv-edge/bin/python edge/06_demo_clip.py
```

```bash
scp -r data/processed/demo pi@<pi-address>:coilcv/
```

On the Pi (the recording is replayed in real time; frames that arrive while the detector is busy are skipped,
as with a camera):

```bash
~/coilcv-venv/bin/python edge/pi/pi_runtime.py --video demo/T02_roi.mp4 --config demo/demo.json --out results/edge/runtime/demo_realtime
```

Add `--save-video screen.mp4` to record the screen, `--show` for a window (needs `opencv-python` with GUI instead of
the headless build). Back on the computer: `.venv-edge/bin/python edge/06_demo_clip.py --check results/edge/runtime/demo_realtime`.

## With a camera

```bash
~/coilcv-venv/bin/python edge/pi/pi_runtime.py --camera 0 --roi X0 Y0 X1 Y1 --k MM_PER_PX --show
```

`--picamera` for the CSI camera (`sudo apt install python3-picamera2`, venv made with `--system-site-packages`).
The ROI must hold the wire band and the nozzle tip, about 320 px wide; `--k` comes from the slot width in px
(coilcv calibration). Not tested yet: no camera was connected to the module.
