"""Open a video so that frames have the same orientation with every OpenCV version.

Why: phone clips (.mov/.mp4) store the camera rotation in the track header. OpenCV turns the frames
by it automatically, but the direction depends on the version: OpenCV 4.6 reads the rotation of our
iPhone clips as 270 deg, OpenCV >= 5 as 90 deg, so their frames differ by 180 deg. Every ROI in a setup
table (band_y, band_x, nozzle_band_y) is in pixels of the frame, so the same table pointed at different
rows depending on the installed OpenCV.

Fix: switch the automatic rotation off, read the rotation from the container ourselves (the `tkhd`
matrix of the video track) and turn the frame in one fixed way. The coilcv convention is the one all
results of the thesis were made with (OpenCV 4.6): a clip with a 90 deg display rotation is turned
90 deg counter-clockwise. Videos without a rotation (synthetic, most cameras) are not touched.

Usage: replace cv2.VideoCapture(path) with open_video(path); read/grab/set/get/release work as before,
and CAP_PROP_FRAME_WIDTH/HEIGHT describe the turned frame.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import cv2
import numpy as np

# display rotation of the track (deg) -> how coilcv turns the stored frame
COILCV_TURN = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta"}


def _boxes(f, start: int, end: int):
    """Yield (type, payload_start, box_end) of ISO-BMFF boxes between start and end."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, typ = struct.unpack(">I4s", head)
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            return
        yield typ, pos + hdr, pos + size
        pos += size


def _video_track_rotation(f, start: int, end: int) -> int | None:
    """Rotation (deg) of the first video track inside moov, from its tkhd matrix."""
    for typ, p0, p1 in _boxes(f, start, end):
        if typ != b"trak":
            continue
        angle, is_video = None, False
        for t2, q0, q1 in _boxes(f, p0, p1):
            if t2 == b"tkhd":
                f.seek(q0)
                version = f.read(1)[0]
                f.seek(q0 + 4 + (32 if version == 1 else 20) + 16)   # skip times/ids, reserved, layer...
                a, b, _u, c, d = struct.unpack(">5i", f.read(20))
                angle = int(round(math.degrees(math.atan2(b, a)))) % 360
            elif t2 == b"mdia":
                for t3, r0, _r1 in _boxes(f, q0, q1):
                    if t3 == b"hdlr":
                        f.seek(r0 + 8)
                        is_video = f.read(4) == b"vide"
        if is_video and angle is not None:
            return angle
    return None


def display_rotation(path: str | Path) -> int:
    """Display rotation of a .mov/.mp4 video track in degrees (0, 90, 180, 270); 0 if not found."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            for typ, p0, p1 in _boxes(f, 0, size):
                if typ == b"moov":
                    rot = _video_track_rotation(f, p0, p1)
                    return int(round(rot / 90.0)) * 90 % 360 if rot is not None else 0
    except (OSError, struct.error, IndexError):
        pass
    return 0


class Video:
    """cv2.VideoCapture with the coilcv frame orientation (see the module docstring)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        self.rotation = display_rotation(self.path)
        self.turn = COILCV_TURN.get(self.rotation)
        if self.turn is not None and not self.cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0):
            raise RuntimeError(f"{self.path}: this OpenCV cannot switch automatic rotation off")

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        if ok and self.turn is not None:
            frame = cv2.rotate(frame, self.turn)
        return ok, frame

    def grab(self) -> bool:
        return self.cap.grab()

    def set(self, prop: int, value: float) -> bool:
        return self.cap.set(prop, value)

    def get(self, prop: int) -> float:
        if self.rotation in (90, 270) and prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            other = cv2.CAP_PROP_FRAME_HEIGHT if prop == cv2.CAP_PROP_FRAME_WIDTH else cv2.CAP_PROP_FRAME_WIDTH
            return self.cap.get(other)
        return self.cap.get(prop)

    def release(self) -> None:
        self.cap.release()


def open_video(path: str | Path) -> Video:
    return Video(path)
