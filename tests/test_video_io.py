"""Frame orientation must not depend on the OpenCV version (src/utils/video_io.py)."""
import math
import struct
from pathlib import Path

import cv2
import pytest

from src.utils.video_io import COILCV_TURN, display_rotation, open_video

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo" / "videos" / "synthetic_stall.mp4"


def box(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), typ) + payload


def tkhd(angle_deg: int) -> bytes:
    a = round(math.cos(math.radians(angle_deg))) << 16
    b = round(math.sin(math.radians(angle_deg))) << 16
    matrix = struct.pack(">9i", a, b, 0, -b, a, 0, 0, 0, 1 << 30)
    body = bytes([0, 0, 0, 3]) + bytes(20) + bytes(8) + bytes(8) + matrix + struct.pack(">II", 1920 << 16, 1080 << 16)
    return box(b"tkhd", body)


def fake_mov(tmp_path: Path, angle_deg: int) -> Path:
    hdlr = box(b"hdlr", bytes(4) + bytes(4) + b"vide" + bytes(12) + b"\0")
    trak = box(b"trak", tkhd(angle_deg) + box(b"mdia", hdlr))
    p = tmp_path / f"rot{angle_deg}.mov"
    p.write_bytes(box(b"ftyp", b"qt  " + bytes(4)) + box(b"mdat", bytes(16)) + box(b"moov", trak))
    return p


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotation_read_from_container(tmp_path, angle):
    assert display_rotation(fake_mov(tmp_path, angle)) == angle


def test_not_a_video_means_no_rotation(tmp_path):
    p = tmp_path / "x.mov"
    p.write_bytes(b"not a video")
    assert display_rotation(p) == 0


def test_coilcv_convention():
    # the thesis results were made with OpenCV 4.6, which turns a 90 deg phone clip counter-clockwise
    assert COILCV_TURN[90] == cv2.ROTATE_90_COUNTERCLOCKWISE


def test_unrotated_video_is_read_as_is():
    v = open_video(DEMO)
    ok, f = v.read()
    raw = cv2.VideoCapture(str(DEMO))
    ok2, g = raw.read()
    assert ok and ok2 and (f == g).all()
    assert (v.get(cv2.CAP_PROP_FRAME_WIDTH), v.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (f.shape[1], f.shape[0])
