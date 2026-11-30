"""Wire / nozzle detector on NCNN: the only inference code that runs on the Raspberry Pi.

Needs only ncnn, numpy and opencv (no torch, no ultralytics). Model folder = the NCNN export of
edge/05_export_bench.py (model.ncnn.param + model.ncnn.bin + metadata.yaml, input in0 3xSxS RGB 0..1 with S = imgsz of the export, output out0
6 x N: cx, cy, w, h in input pixels, then the scores of class 0 wire and class 1 nozzle).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import ncnn

CLASSES = ("wire", "nozzle")


@dataclass
class Box:
    x: float          # centre, px of the input crop
    y: float
    w: float
    h: float
    conf: float


def metadata_imgsz(path: Path) -> int | None:
    """imgsz of an Ultralytics metadata.yaml (square export: '- 320'), without a yaml dependency."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    for i, l in enumerate(lines):
        if l.startswith("imgsz:") and i + 1 < len(lines) and lines[i + 1].strip().startswith("- "):
            return int(lines[i + 1].strip()[2:])
    return None


class Detector:
    def __init__(self, model_dir: str | Path, imgsz: int | None = None, threads: int = 3, conf: float = 0.25):
        d = Path(model_dir)
        if imgsz is None:                                  # input size of the export (metadata.yaml), else 320
            imgsz = metadata_imgsz(d / "metadata.yaml") or 320
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        if self.net.load_param(str(d / "model.ncnn.param")) or self.net.load_model(str(d / "model.ncnn.bin")):
            raise FileNotFoundError(f"NCNN model not found in {d}")
        self.imgsz, self.conf = imgsz, conf

    def letterbox(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = bgr.shape[:2]
        s = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * s)), int(round(w * s))
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else bgr
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        out = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        out[top:top + nh, left:left + nw] = img
        return out, s, left, top

    def __call__(self, bgr: np.ndarray) -> dict[str, Box | None]:
        """Best box per class (or None), in pixels of the given crop."""
        img, s, left, top = self.letterbox(bgr)
        mat = ncnn.Mat.from_pixels(img, ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.imgsz, self.imgsz)
        mat.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0] * 3)
        ex = self.net.create_extractor()
        ex.input("in0", mat)
        _, out = ex.extract("out0")
        a = np.array(out)                                  # 6 x N
        res: dict[str, Box | None] = {}
        for c, name in enumerate(CLASSES):
            sc = a[4 + c]
            j = int(sc.argmax())
            if sc[j] < self.conf:
                res[name] = None
                continue
            cx, cy, w, h = a[:4, j]
            res[name] = Box((cx - left) / s, (cy - top) / s, w / s, h / s, float(sc[j]))
        return res
