"""Depth from the CHECK camera: open the RealSense, find the brick as a raised blob.

The table is the plane; a brick is what stands above it. This is witness 1 of the pick
gate ("something is really there, and how high") and, until a where model exists, the
WHERE claim itself. A photo of a brick is flat: height under the floor, no blob.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def open_realsense(serial: str | None = None, width: int = 640, height: int = 480, fps: int = 30):
    """Open the first (or given) RealSense with depth aligned to colour, via the PhysicalAI runtime."""
    from physicalai.capture.cameras.realsense._camera import RealSenseCamera

    if serial is None:
        import pyrealsense2 as rs

        devs = rs.context().query_devices()
        if len(devs) == 0:
            raise RuntimeError("no RealSense found")
        serial = devs[0].get_info(rs.camera_info.serial_number)
    cam = RealSenseCamera(serial_number=serial, width=width, height=height, fps=fps, enable_depth=True)
    cam.connect()
    return cam


class BlobFinder:
    """Find the one raised object in a depth image (mm, aligned to colour).

    table_mm is learned from the first frames as the median depth of the picture (the table fills
    most of it). A pixel is "raised" when it is more than min_height_mm closer than the table.
    """

    def __init__(self, min_height_mm: float = 8.0, max_height_mm: float = 80.0,
                 min_area_px: int = 300, max_area_px: int = 40000):
        self.min_h, self.max_h = min_height_mm, max_height_mm
        self.min_area, self.max_area = min_area_px, max_area_px
        self.table_mm: float | None = None

    def learn_table(self, depth: np.ndarray) -> float:
        valid = depth[depth > 0]
        self.table_mm = float(np.median(valid)) if valid.size else 0.0
        return self.table_mm

    def height_map(self, depth: np.ndarray) -> np.ndarray:
        if self.table_mm is None:
            self.learn_table(depth)
        h = (self.table_mm - depth.astype(np.float32))
        h[depth == 0] = 0.0
        return h

    def find(self, depth: np.ndarray):
        """Return (x, y, w, h, height_mm, angle_deg) of the largest raised blob, or None."""
        h = self.height_map(depth)
        mask = ((h > self.min_h) & (h < self.max_h)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area or area > self.max_area:
                continue
            if best is None or area > cv2.contourArea(best):
                best = c
        if best is None:
            return None
        x, y, w, hh = cv2.boundingRect(best)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(best)
        if rw < rh:
            ang += 90.0
        inside = h[y:y + hh, x:x + w]
        top = float(np.percentile(inside[inside > self.min_h], 80)) if np.any(inside > self.min_h) else 0.0
        return int(x), int(y), int(w), int(hh), top, float(((ang + 90) % 180) - 90)

    def is_flat_at(self, depth: np.ndarray, x: int, y: int, r: int = 20) -> bool:
        """True when nothing stands above the table around (x, y): a photo, or an empty place."""
        h = self.height_map(depth)
        win = h[max(0, y - r):y + r, max(0, x - r):x + r]
        return not np.any(win > self.min_h)


def pixel_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
