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
