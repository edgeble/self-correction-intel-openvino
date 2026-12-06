#!/usr/bin/env python3
"""Drive the arm from a shell, one command at a time (motors on, slow moves). For teaching from the laptop.

    python -m cell.arm pose                      print the joints
    python -m cell.arm delta lift +6 elbow -4    move some joints by amounts (names: pan lift elbow wrist roll grip)
    python -m cell.arm goto -22 -100 -19 95 50 60
    python -m cell.arm brick                     the brick's pixel from the CHECK camera (zone from PICK_ROI)
    python -m cell.arm snap                      save /tmp/arm_view.jpg from the CHECK camera with the zone drawn
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

NAMES = ["pan", "lift", "elbow", "wrist", "roll", "grip"]
CAL = os.environ.get("CALIB", "data/follower.json")
PORT = os.environ.get("PORT", "/dev/ttyACM0")


def robot():
    from physicalai_so101_plugin import SO101
    r = SO101(port=PORT, calibration=CAL, role="follower"); r.connect(); return r


def move(r, target, seconds=1.5):
    p0 = np.array(r.get_observation().joint_positions, np.float32); target = np.asarray(target, np.float32)
    n = max(10, int(seconds * 25))
    for i in range(1, n + 1):
        r.send_action(p0 + (target - p0) * i / n); time.sleep(seconds / n)
    time.sleep(0.4)
    return np.array(r.get_observation().joint_positions, np.float32)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "pose"
    if cmd in ("brick", "snap"):
        import cv2
        from cell.depth import BlobFinder, open_realsense
        cam = open_realsense(); c, d = cam.read_rgbd(); cam.close()
        f = BlobFinder(); b = f.find(d.data)
        if cmd == "brick":
            print("brick:", None if b is None else {"px": [b[0] + b[2] / 2, b[1] + b[3] / 2], "angle": round(b[5], 1), "height_mm": round(b[4])})
            return 0
        img = cv2.cvtColor(c.data, cv2.COLOR_RGB2BGR)
        if f.roi: x, y, w, h = f.roi; cv2.rectangle(img, (x, y), (x + w, y + h), (255, 200, 0), 1)
        if b: x, y, w, h, hm, ang = b; cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.imwrite("/tmp/arm_view.jpg", img); print("saved /tmp/arm_view.jpg"); return 0
    r = robot()
    try:
        p = np.array(r.get_observation().joint_positions, np.float32)
        if cmd == "pose":
            print("pose:", np.round(p, 1).tolist())
        elif cmd == "delta":
            t = p.copy()
            for name, val in zip(argv[2::2], argv[3::2]):
                j = NAMES.index(name); t[j] = float(np.clip(t[j] + float(val), 0 if j == 5 else -100, 100))
            print("pose:", np.round(move(r, t), 1).tolist())
        elif cmd == "goto":
            t = np.array([float(v) for v in argv[2:8]], np.float32)
            print("pose:", np.round(move(r, t, seconds=2.5), 1).tolist())
    finally:
        r.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
