"""Step 1 of the YOLO edge branch: which compact detector fits the Raspberry Pi 4 Model B (4 GB)?

For every candidate the script builds the architecture from its config (no weights are downloaded),
with our 2 classes (wire, nozzle), and measures:
  params            number of trainable parameters
  GFLOPs            at the input sizes 640 / 416 / 320 (ultralytics counting, the same as in its benchmarks)
  weights_MB        size of the deployed weights: fp32 (NCNN default) and int8
  act_MB            activation memory: sum of all layer outputs for one image (upper bound, YOLO keeps skips)
Then it estimates for the Pi 4:
  RAM_MB  = RUNTIME_BASE_MB + weights_fp32 + 2 * act_MB             (2x: im2col / workspace buffers)
  FPS     = throughput_Pi4(GFLOPs) / GFLOPs
  throughput_Pi5(G) is calibrated on the published Ultralytics Pi 5 NCNN benchmark (YOLO26n, YOLO26s at 640),
  interpolated in log(G) between the two points; Pi 4 = Pi 5 / PI5_OVER_PI4, and 3 of 4 cores are used.
Step 5 replaces these estimates with the FPS and RAM measured on the board.

Run:  .venv-edge/bin/python edge/01_select_model.py
Out:  results/edge/model_selection.csv, model_selection.md, model_selection.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "edge"

# ---- target hardware: Raspberry Pi 4 Model B, 4 GB ---------------------------------------------
PI4 = {"cpu": "4x Cortex-A72 @ 1.5 GHz", "ram_GB": 4, "cores_for_inference": 3, "cores_total": 4}
RAM_LIMIT_MB = 1024          # model budget; OS, camera, motor control and logger use the rest
FPS_MIN = 10                 # lag events last 1-4 s -> >= 10 fps catches them
FPS_GOAL = 25                # 5 frames per revolution at 300 rpm, thesis eq. (62)
RUNTIME_BASE_MB = 80         # python + opencv + ncnn process without the model (assumption, measured in step 5)

# ---- calibration: Ultralytics Raspberry Pi guide, Pi 5, NCNN, FP32, 640, ultralytics 8.4.108 -----
# https://docs.ultralytics.com/guides/raspberry-pi  (inference only, no pre/post-processing)
PI5_NCNN_MS = {"yolo26n": 67.03, "yolo26s": 172.88}
PI5_OVER_PI4 = 2.5           # Pi 5 CPU is 2-3x faster than Pi 4 (Raspberry Pi Ltd); mid value

# ---- candidates; COCO mAP50-95 at 640 as an accuracy prior (Ultralytics model docs) ---------------
CANDIDATES = [
    ("yolov5n", "yolov5n.yaml", 34.3),
    ("yolov8n", "yolov8n.yaml", 37.3),
    ("yolo11n", "yolo11n.yaml", 39.5),
    ("yolo26n", "yolo26n.yaml", 40.1),
    ("yolo11s", "yolo11s.yaml", 47.0),
    ("yolo26s", "yolo26s.yaml", 47.8),
]
NMS_FREE = {"yolo26n", "yolo26s"}   # end-to-end head: no NMS step on the Pi
IMGSZ = (640, 416, 320)
NC = 2                               # wire, nozzle


def _with_nc(cfg: str, nc: int = NC) -> torch.nn.Module:
    return DetectionModel(cfg, nc=nc, verbose=False).eval()


def activation_mb(model: torch.nn.Module, imgsz: int) -> float:
    total = 0

    def hook(_m, _i, out):
        nonlocal total
        outs = out if isinstance(out, (list, tuple)) else [out]
        for o in outs:
            if torch.is_tensor(o):
                total += o.numel()
            elif isinstance(o, (list, tuple)):
                total += sum(t.numel() for t in o if torch.is_tensor(t))
    hs = [layer.register_forward_hook(hook) for layer in model.model]
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz))
    for h in hs:
        h.remove()
    return total * 4 / 2**20


def pi5_throughput(gflops: float, calib: dict[str, float]) -> float:
    """Effective GFLOP/s of the Pi 5 for a model of this size, log-interpolated between the calib points."""
    (g1, t1), (g2, t2) = sorted(calib.items())
    x = (math.log(gflops) - math.log(g1)) / (math.log(g2) - math.log(g1))
    x = min(max(x, 0.0), 1.0)
    return t1 + x * (t2 - t1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pi5-over-pi4", type=float, default=PI5_OVER_PI4)
    ap.add_argument("--imgsz", type=int, default=320, help="input size used for the decision")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, models = [], {}
    for name, cfg, coco in CANDIDATES:
        m = _with_nc(cfg)
        models[name] = m
        params = sum(p.numel() for p in m.parameters())
        row = {"model": name, "params_M": round(params / 1e6, 3), "coco_mAP50_95": coco,
               "nms_free": name in NMS_FREE,
               "weights_fp32_MB": round(params * 4 / 2**20, 1), "weights_int8_MB": round(params / 2**20, 1)}
        for s in IMGSZ:
            row[f"GFLOPs_{s}"] = round(get_flops(m, s), 2)
        rows.append(row)
    df = pd.DataFrame(rows)

    # calibration with the same FLOP counting, COCO head (80 classes) as in the published benchmark
    calib = {}
    for name, ms in PI5_NCNN_MS.items():
        g = get_flops(_with_nc(f"{name}.yaml", nc=80), 640)
        calib[g] = g / (ms / 1000)          # GFLOP/s
    core_share = PI4["cores_for_inference"] / PI4["cores_total"]

    for s in IMGSZ:
        thr = df[f"GFLOPs_{s}"].map(lambda g: pi5_throughput(g, calib) / args.pi5_over_pi4 * core_share)
        df[f"fps_pi4_{s}"] = (thr / df[f"GFLOPs_{s}"]).round(1)
    s = args.imgsz
    df[f"act_MB_{s}"] = [round(activation_mb(models[n], s), 1) for n in df.model]
    df[f"ram_pi4_MB_{s}"] = (RUNTIME_BASE_MB + df.weights_fp32_MB + 2 * df[f"act_MB_{s}"]).round(0)

    fps = df[f"fps_pi4_{s}"]
    df["fits_ram"] = df[f"ram_pi4_MB_{s}"] <= RAM_LIMIT_MB
    df["fits_fps_min"] = fps >= FPS_MIN
    df["meets_fps_goal"] = fps >= FPS_GOAL
    df["fits"] = df.fits_ram & df.fits_fps_min

    # decision: among models that reach the goal fps take the best COCO prior (NMS-free wins a tie);
    # if none reaches the goal, the fastest model that still fits the minimum
    pool = df[df.fits & df.meets_fps_goal]
    if pool.empty:
        pool = df[df.fits].sort_values(f"fps_pi4_{s}", ascending=False).head(1)
    choice = pool.sort_values(["coco_mAP50_95", "nms_free"], ascending=False).iloc[0]
    ref = df[df.fits & (df.model != choice.model)].sort_values("coco_mAP50_95", ascending=False)
    ref = ref.iloc[0] if not ref.empty else None
    df["role"] = ""
    df.loc[df.model == choice.model, "role"] = "chosen"
    if ref is not None:
        df.loc[df.model == ref.model, "role"] = "accuracy reference"

    df.to_csv(OUT / "model_selection.csv", index=False)
    plot(df, s)
    write_md(df, s, choice, ref, calib, args.pi5_over_pi4)
    print(df[["model", "params_M", f"GFLOPs_{s}", "weights_fp32_MB", f"ram_pi4_MB_{s}", f"fps_pi4_{s}",
              "coco_mAP50_95", "fits", "role"]].to_string(index=False))
    print(f"\nchosen: {choice.model}" + (f"   reference: {ref.model}" if ref is not None else ""))
    print(f"-> {OUT / 'model_selection.md'}")


def plot(df: pd.DataFrame, s: int) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(df))
    colors = ["#1f6f8b" if r == "chosen" else "#8fb9c9" if f else "#c9c9c9" for r, f in zip(df.role, df.fits)]
    ax.bar(x, df[f"fps_pi4_{s}"], color=colors)
    for i, (f, g) in enumerate(zip(df[f"fps_pi4_{s}"], df[f"GFLOPs_{s}"])):
        ax.text(i, f + 0.6, f"{f:.0f} fps\n{g:.1f} GFLOPs", ha="center", va="bottom", fontsize=8)
    ax.axhline(FPS_MIN, color="#b33", ls="--", lw=1)
    ax.axhline(FPS_GOAL, color="#3a3", ls="--", lw=1)
    ax.text(len(df) - 0.5, FPS_MIN, f"min {FPS_MIN} fps", color="#b33", ha="right", va="bottom", fontsize=8)
    ax.text(len(df) - 0.5, FPS_GOAL, f"goal {FPS_GOAL} fps", color="#3a3", ha="right", va="bottom", fontsize=8)
    ax.set_xticks(list(x), df.model)
    ax.set_ylabel(f"estimated FPS on Pi 4 (NCNN, 3 cores, {s}x{s})")
    ax.set_ylim(0, max(df[f"fps_pi4_{s}"].max() * 1.3, FPS_GOAL * 1.3))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "model_selection.png", dpi=200)
    plt.close(fig)


def write_md(df, s, choice, ref, calib, ratio) -> None:
    cols = ["model", "params_M", f"GFLOPs_{s}", "weights_fp32_MB", "weights_int8_MB", f"ram_pi4_MB_{s}",
            f"fps_pi4_640", f"fps_pi4_{s}", "coco_mAP50_95", "nms_free", "fits", "role"]
    t = df[cols].astype(str)
    table = "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                      + ["| " + " | ".join(r) + " |" for r in t.values])
    cal = ", ".join(f"{g:.2f} GFLOPs -> {t:.0f} GFLOP/s" for g, t in sorted(calib.items()))
    why = (f"**{choice.model}**: {choice.params_M} M parameters, {choice[f'GFLOPs_{s}']} GFLOPs at {s}, "
           f"~{choice[f'ram_pi4_MB_{s}']:.0f} MB RAM and ~{choice[f'fps_pi4_{s}']:.0f} fps estimated on the Pi 4 "
           f"(goal {FPS_GOAL}, minimum {FPS_MIN}). "
           + ("Among the models that reach the goal it has the best COCO accuracy prior"
              if choice.meets_fps_goal else
              f"No candidate reaches the goal of {FPS_GOAL} fps, so the fastest model that fits the limits is chosen; "
              "it also has the best COCO accuracy prior of the nano models")
           + (", and its end-to-end head needs no NMS on the Pi" if choice.nms_free else "") + ".")
    text = f"""# Step 1. Model selection for Raspberry Pi 4 Model B (4 GB)

Generated by `edge/01_select_model.py`. Architectures built from config with 2 classes (wire, nozzle); no weights downloaded.

## Limits
* RAM for the model <= {RAM_LIMIT_MB} MB of 4 GB; 3 of 4 cores for inference, 1 for motor control.
* FPS >= {FPS_MIN} (lag events last 1-4 s); goal >= {FPS_GOAL} (5 frames per revolution at 300 rpm, eq. (62)).
* Decision input size {s}x{s}: the coilcv ROI (wire band + nozzle, about 260x205 px in T06/T07) fits without downscaling.

## Candidates

{table}

## Estimate method
* FPS: Pi 5 NCNN throughput calibrated on the Ultralytics Raspberry Pi benchmark ({cal}),
  log-interpolated by model size; Pi 4 = Pi 5 / {ratio}; x 3/4 cores. Not a measurement: step 5 measures it on the board.
* RAM: {RUNTIME_BASE_MB} MB runtime + fp32 weights + 2 x activations at {s} (upper bound).

## Choice
{why}
""" + (f"\nAccuracy reference (trained too, for comparison): **{ref.model}** ({ref[f'fps_pi4_{s}']:.0f} fps estimated).\n"
       if ref is not None else "")
    (OUT / "model_selection.md").write_text(text)


if __name__ == "__main__":
    main()
