"""Frame comparison helpers: change detection, settle-waiting, changed-region crops.

Works on PIL images and small numpy arrays; no OS calls, so it's testable anywhere.
"""
from __future__ import annotations

import io
import time
from typing import Callable

import numpy as np
from PIL import Image

SMALL_W = 192  # width of the thumbnail used for change detection


def small_gray(img: Image.Image, width: int = SMALL_W) -> np.ndarray:
    h = max(1, round(img.height * width / img.width))
    return np.asarray(img.convert("L").resize((width, h), Image.BILINEAR), dtype=np.int16)


def changed_fraction(a: np.ndarray, b: np.ndarray, thresh: int = 18) -> float:
    if a.shape != b.shape:
        return 1.0
    return float((np.abs(a - b) > thresh).mean())


def changed_bbox(a: np.ndarray, b: np.ndarray, full_size: tuple[int, int],
                 thresh: int = 18, pad: int = 16) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of what changed, in full-size pixel coords."""
    if a.shape != b.shape:
        return (0, 0, *full_size)
    mask = np.abs(a - b) > thresh
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    sx = full_size[0] / a.shape[1]
    sy = full_size[1] / a.shape[0]
    x0 = max(0, int(xs.min() * sx) - pad)
    y0 = max(0, int(ys.min() * sy) - pad)
    x1 = min(full_size[0], int((xs.max() + 1) * sx) + pad)
    y1 = min(full_size[1], int((ys.max() + 1) * sy) + pad)
    return (x0, y0, x1, y1)


def wait_settled(grab_small: Callable[[], np.ndarray], timeout: float = 1.5,
                 quiet_frames: int = 3, interval: float = 0.05, eps: float = 0.001,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 abort: Callable[[], bool] | None = None) -> tuple[bool, float, np.ndarray]:
    """Poll until `quiet_frames` consecutive frames are unchanged, or timeout.

    Returns (settled, seconds_waited, last_frame). A spinner or video keeps it from
    settling; the caller still gets the latest frame after `timeout`.
    """
    t0 = clock()
    last = grab_small()
    quiet = 0
    while clock() - t0 < timeout:
        if abort and abort():
            break
        sleep(interval)
        cur = grab_small()
        if changed_fraction(last, cur) <= eps:
            quiet += 1
            if quiet >= quiet_frames:
                return True, clock() - t0, cur
        else:
            quiet = 0
        last = cur
    return False, clock() - t0, last


def to_jpeg(img: Image.Image, max_edge: int = 1280, quality: int = 72) -> tuple[bytes, float]:
    """Downscale so the long edge is <= max_edge; returns (bytes, scale applied)."""
    scale = min(1.0, max_edge / max(img.width, img.height))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue(), scale
