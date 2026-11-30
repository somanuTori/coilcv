# coilcv on the Raspberry Pi 4: benchmark

What runs on the board: `ncnn_detector.py` (NCNN inference of the wire / nozzle detector) and `pi_bench.py`
(speed, memory and accuracy check). The models are in `models/` (NCNN export of `edge/05_export_bench.py`),
the test frames in `bench_frames/` (60 ROI crops of the lab video T02_15cm_003, never used for training).

## 1. Prepare the Pi (once)

Raspberry Pi OS **64-bit** (Bookworm). Check: `uname -m` must print `aarch64`.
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
