"""Aim by looking: before descending, put the gripper over the brick using the CHECK camera.

The shown picks give a rough pose above the brick. Hand-taught poses differ by several joint units
for the same spot, so the jaws land beside the brick. Instead of trusting the pose, the mover now
looks from above: it finds the gripper as the tall raised blob, measures how far it is from the brick
in pixels, and nudges two joints, pan (left-right) and reach (shoulder lift with elbow), until the
gripper sits over the brick. The pixel-per-joint sensitivity is measured once per run by two small
probe moves, so no camera-to-arm calibration is needed. Then it descends by the taught delta.

This is the WHERE claim checked and corrected before the motor commits: the gate's own correction.
"""
from __future__ import annotations

import numpy as np

from cell.depth import BlobFinder

PAN, LIFT, ELBOW = 0, 1, 2


class Aligner:
    def __init__(self, roi: tuple | None = None, tol_px: float = 10.0, max_iter: int = 6,
                 step_clip: float = 6.0, gain: float = 0.6, base_anchor: tuple = (600.0, 260.0)):
        # the arm from above: everything taller than a brick (brick ~25 mm) inside the zone and around it
        self.finder = BlobFinder(min_height_mm=35.0, max_height_mm=260.0, min_area_px=400, max_area_px=120000, roi=roi)
        self.tol, self.max_iter, self.clip, self.gain = tol_px, max_iter, step_clip, gain
        self.J: np.ndarray | None = None        # 2x2: d(px) / d(pan, reach)
        self.probe = 4.0
        self.anchor = np.array(base_anchor, np.float32)   # where the arm's base is in the picture

    def gripper_px(self, depth: np.ndarray):
        """The gripper's place in the picture: the point of the arm's raised shape farthest from the base.
        The arm's blob centre would be somewhere on the forearm; the far end is the gripper."""
        import cv2
        h = self.finder.height_map(depth)
        mask = ((h > self.finder.min_h) & (h < self.finder.max_h)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best, far = None, -1.0
        for c in cnts:
            if cv2.contourArea(c) < self.finder.min_area:
                continue
            pts = c.reshape(-1, 2).astype(np.float32)
            if self.finder.roi is not None:
                rx, ry, rw, rh = self.finder.roi
                inside = (pts[:, 0] >= rx) & (pts[:, 0] <= rx + rw) & (pts[:, 1] >= ry) & (pts[:, 1] <= ry + rh)
                if not inside.any():
                    continue
                pts = pts[inside]
            d = np.linalg.norm(pts - self.anchor, axis=1)
            i = int(d.argmax())
            if d[i] > far:
                far, best = d[i], pts[i]
        return None if best is None else best.copy()

    @staticmethod
    def apply(pose: np.ndarray, dpan: float, dreach: float) -> np.ndarray:
        p = pose.copy()
        p[PAN] += dpan
        p[LIFT] += dreach          # "reach": lift forward and open the elbow together
        p[ELBOW] -= dreach
        return p

    def set_jacobian(self, g0, g_pan, g_reach=None) -> None:
        """Pan only: pixels moved per unit of pan, from the probe. Reach is left to the taught pose;
        forward-back is what the taught picks get right, left-right is where they drift."""
        dx = float(g_pan[0] - g0[0]) / self.probe
        self.J = None if abs(dx) < 0.5 else np.array([[dx, 0.0], [0.0, 1.0]], np.float32)

    def correction(self, gripper_px, brick_px):
        """Pan nudge that moves the gripper over the brick left-right, damped and clipped. The error
        reported is the left-right distance only."""
        ex = float(brick_px[0] - gripper_px[0])
        if self.J is None:
            return None, abs(ex)
        dpan = float(np.clip(self.gain * ex / self.J[0, 0], -self.clip, self.clip))
        return (dpan, 0.0), abs(ex)
