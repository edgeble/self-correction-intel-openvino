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

    def __init__(self, min_height_mm: float = 8.0, max_height_mm: float = 60.0,
                 min_area_px: int = 300, max_area_px: int = 15000, roi: tuple | None = None):
        """roi = (x, y, w, h) in pixels: only blobs whose centre lies inside count. Set it to the pick
        zone so the arm, hands and the plates are never taken for a brick. Env PICK_ROI="x,y,w,h" also works."""
        import os
        self.min_h, self.max_h = min_height_mm, max_height_mm
        self.min_area, self.max_area = min_area_px, max_area_px
        if roi is None and os.environ.get("PICK_ROI"):
            roi = tuple(int(v) for v in os.environ["PICK_ROI"].split(","))
        self.roi = roi
        self.table_mm: float | None = None

    def learn_table(self, depth: np.ndarray) -> float:
        """Fit the table as a plane z = a*x + b*y + c through the depth picture, so a camera that is not
        exactly vertical still gives a flat table and raised objects. Two passes: fit everything, then
        refit on the points within 15 mm of the first plane (the table), leaving objects out."""
        H, W = depth.shape
        ys, xs = np.mgrid[0:H:4, 0:W:4]
        z = depth[::4, ::4].astype(np.float32)
        m = z > 0
        if m.sum() < 100:
            self.plane = None; self.table_mm = 0.0; return 0.0
        A = np.stack([xs[m], ys[m], np.ones(m.sum())], 1).astype(np.float32)
        coef, *_ = np.linalg.lstsq(A, z[m], rcond=None)
        resid = z[m] - A @ coef
        keep = np.abs(resid) < 15.0
        if keep.sum() > 100:
            coef, *_ = np.linalg.lstsq(A[keep], z[m][keep], rcond=None)
        self.plane = coef
        self.table_mm = float(np.median(z[m]))
        return self.table_mm

    def height_map(self, depth: np.ndarray) -> np.ndarray:
        """Height of every pixel above the table plane, in mm (positive = raised)."""
        if getattr(self, "plane", None) is None:
            self.learn_table(depth)
        if self.plane is None:
            return np.zeros(depth.shape, np.float32)
        H, W = depth.shape
        ys, xs = np.mgrid[0:H, 0:W]
        table = (self.plane[0] * xs + self.plane[1] * ys + self.plane[2]).astype(np.float32)
        h = table - depth.astype(np.float32)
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
            if self.roi is not None:
                bx, by, bw, bh = cv2.boundingRect(c)
                cx, cy = bx + bw / 2, by + bh / 2
                rx, ry, rw, rh = self.roi
                if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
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
