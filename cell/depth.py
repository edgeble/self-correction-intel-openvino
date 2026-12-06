"""Depth from the CHECK camera: open the RealSense, find the brick as a raised blob.

The table is the plane; a brick is what stands above it. This is witness 1 of the pick
gate ("something is really there, and how high") and, until a where model exists, the
WHERE claim itself. A photo of a brick is flat: height under the floor, no blob.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class _Frame:
    def __init__(self, data):
        self.data = data


class RealSense:
    """The RealSense through pyrealsense2 directly: colour (RGB) and depth (mm) aligned to colour.
    read_rgbd() returns two objects with a .data array, the same shape the PhysicalAI wrapper gives."""

    def __init__(self, serial: str | None = None, width: int = 640, height: int = 480, fps: int = 30):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        for _ in range(10):                      # let exposure settle
            self.pipe.wait_for_frames()

    def read_rgbd(self):
        fr = self.align.process(self.pipe.wait_for_frames())
        color = np.asanyarray(fr.get_color_frame().get_data()).copy()
        depth = np.asanyarray(fr.get_depth_frame().get_data()).copy()
        return _Frame(color), _Frame(depth)

    def read(self):
        return self.read_rgbd()[0]

    def close(self):
        self.pipe.stop()


def open_realsense(serial: str | None = None, width: int = 640, height: int = 480, fps: int = 30):
    """Open the first (or given) RealSense with depth aligned to colour."""
    return RealSense(serial, width, height, fps)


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
        """Fit the table as a plane z = a*x + b*y + c, so a camera that is not exactly vertical still gives a
        flat table and raised objects. Robust: start from the pixels nearest the median depth, then refit
        four times keeping only points within a shrinking band (40, 20, 10, 6 mm) of the current plane, so
        the arm, the plates and the bricks drop out of the fit."""
        H, W = depth.shape
        ys, xs = np.mgrid[0:H:4, 0:W:4]
        z = depth[::4, ::4].astype(np.float32)
        m = z > 0
        if m.sum() < 100:
            self.plane = None; self.table_mm = 0.0; return 0.0
        A = np.stack([xs[m], ys[m], np.ones(m.sum())], 1).astype(np.float32)
        zz = z[m]
        med = np.median(zz)
        keep = np.abs(zz - med) < 80.0                      # a first guess: around the median depth
        coef = None
        for band in (40.0, 20.0, 10.0, 6.0):
            if keep.sum() < 100:
                break
            coef, *_ = np.linalg.lstsq(A[keep], zz[keep], rcond=None)
            resid = zz - A @ coef
            keep = np.abs(resid) < band
        if coef is None:
            coef, *_ = np.linalg.lstsq(A, zz, rcond=None)
        self.plane = coef
        self.table_mm = float(med)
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
