#!/usr/bin/env python3
"""Capture brick pictures from the CHECK camera (RealSense D415 above the table).

Saves, per shot: the full colour frame, the aligned depth (16-bit PNG, mm), and a crop
of the brick found as the raised blob in depth. The crops are what Anomalib trains on
and what the judge's bank is cut from. The full frames are for the where model later.

    .venv/bin/python cell/capture.py --out data/bricks --label good      # 40 shots of good bricks
    .venv/bin/python cell/capture.py --out data/bricks --label defect    # 10 shots of defective ones
    .venv/bin/python cell/capture.py --out data/bricks --label good --test   # the 5 good held out

Keys in the window: SPACE saves a shot, q quits. Put ONE brick in the pick zone per shot, move or
turn it between shots. Run from application/backend of the Studio checkout (its venv has pyrealsense2
and OpenCV); the station laptop needs its screen for the window.

Layout written (Anomalib's Folder datamodule reads it as is):
    data/bricks/train/good/*.png      --label good
    data/bricks/test/good/*.png       --label good --test
    data/bricks/test/defect/*.png     --label defect   (defective bricks are always test)
    data/bricks/frames/<stamp>_color.png, _depth.png, _meta.json   every shot, full frame
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from cell.depth import BlobFinder, open_realsense


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bricks")
    ap.add_argument("--label", choices=["good", "defect"], required=True)
    ap.add_argument("--test", action="store_true", help="good bricks held out for the threshold")
    ap.add_argument("--serial", default=None, help="RealSense serial; default: first found")
    ap.add_argument("--crop", type=int, default=160, help="crop side in px around the brick centre")
    ap.add_argument("--every", type=float, default=0.0, help="auto-save every N seconds instead of SPACE")
    ap.add_argument("--headless", action="store_true", help="no window (run over ssh); needs --every and --count")
    ap.add_argument("--count", type=int, default=0, help="stop after this many saved shots (0 = until q)")
    ap.add_argument("--roi", default=None, help="pick zone x,y,w,h in pixels; blobs outside are ignored")
    a = ap.parse_args()

    split = "test" if (a.test or a.label == "defect") else "train"
    crop_dir = Path(a.out) / split / a.label
    frame_dir = Path(a.out) / "frames"
    crop_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)

    cam = open_realsense(a.serial)
    finder = BlobFinder(roi=tuple(int(v) for v in a.roi.split(",")) if a.roi else None)
    n = len(list(crop_dir.glob("*.png")))
    n0 = n
    last = time.monotonic()
    print(f"saving {a.label} crops to {crop_dir} (have {n}); SPACE = save, q = quit")
    while True:
        color, depth = cam.read_rgbd()
        bgr = cv2.cvtColor(color.data, cv2.COLOR_RGB2BGR)
        blob = finder.find(depth.data)
        view = bgr.copy()
        if finder.roi:
            rx, ry, rw, rh = finder.roi
            cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 1)
        if blob:
            x, y, w, h, height_mm, angle = blob
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(view, f"brick {height_mm:.0f} mm  {angle:.0f} deg", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        cv2.putText(view, f"{a.label} {split}  saved {n}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if a.headless:
            k = 0
            time.sleep(0.05)
            cv2.imwrite(str(Path(a.out) / "live.jpg"), view)        # look at it from anywhere
        else:
            cv2.imshow("capture", view)
            k = cv2.waitKey(1) & 0xFF
        auto = a.every > 0 and time.monotonic() - last > a.every
        if k == ord("q") or (a.count and n - n0 >= a.count):
            break
        if (k == ord(" ") or auto) and blob:
            stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            x, y, w, h, height_mm, angle = blob
            cx, cy, s = x + w // 2, y + h // 2, a.crop // 2
            crop = bgr[max(0, cy - s):cy + s, max(0, cx - s):cx + s]
            cv2.imwrite(str(crop_dir / f"{stamp}.png"), crop)
            cv2.imwrite(str(frame_dir / f"{stamp}_color.png"), bgr)
            cv2.imwrite(str(frame_dir / f"{stamp}_depth.png"), depth.data.astype(np.uint16))
            (frame_dir / f"{stamp}_meta.json").write_text(json.dumps(
                {"label": a.label, "split": split, "blob_xywh": [x, y, w, h], "height_mm": height_mm,
                 "angle_deg": angle, "crop_px": a.crop}))
            n += 1
            last = time.monotonic()
            print(f"saved {stamp}  {a.label}  blob {x},{y} {w}x{h}  {height_mm:.0f} mm")
    if not a.headless:
        cv2.destroyAllWindows()
    print(f"done: {n - n0} new {a.label} crops in {crop_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
