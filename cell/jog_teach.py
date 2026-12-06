#!/usr/bin/env python3
"""Teach with the motors ON: you drive the arm with keys, so the poses saved are the poses the servos
really reach under power (hand-moved poses with the motors off replay a few cm away on this arm).

    keys to move (hold or tap):   q / a  base left / right      w / s  shoulder up / down
                                  e / d  elbow                  r / f  wrist bend
                                  t / g  wrist turn             o / p  gripper open / close
    keys to save, per brick:      b  brick in place, arm parked, hand out (reads the brick's pixel)
                                  1  above: jaws open 10 cm over the brick      2  pick: jaws open around it
                                  3  closed on the brick (press p until it grips, then 3)
    once:                         4  closed on air (jaws shut on nothing)       0  rest (parked, out of view)
                                  7 8 9  gripper 10 cm above the green / pink / blue plate
    u  undo last pick   x  save and quit

Run: bash ~/erh/jog.sh   (window needed). Steps are 3 units per tap; hold a key for a slow move.
"""
from __future__ import annotations

import argparse
import json
import select
import sys
import termios
import time
import tty
from pathlib import Path

import cv2
import numpy as np

from cell.depth import BlobFinder, open_realsense

JOG = {ord("q"): (0, +1), ord("a"): (0, -1), ord("w"): (1, -1), ord("s"): (1, +1), ord("e"): (2, +1), ord("d"): (2, -1),
       ord("r"): (3, +1), ord("f"): (3, -1), ord("t"): (4, +1), ord("g"): (4, -1), ord("o"): (5, +1), ord("p"): (5, -1)}
NAMES = ["pan", "lift", "elbow", "wrist", "roll", "grip"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True); ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", default="data/taught.json"); ap.add_argument("--step", type=float, default=3.0)
    a = ap.parse_args()
    from physicalai_so101_plugin import SO101

    robot = SO101(port=a.port, calibration=a.calibration, role="follower")
    robot.connect()
    cam = open_realsense(); finder = BlobFinder()
    out = Path(a.out)
    data = json.loads(out.read_text()) if out.exists() else {"picks": [], "bowls": {}, "rest": None, "closed_gripper": None, "closed_empty": None}
    pose = np.array(robot.get_observation().joint_positions, dtype=np.float32)
    pending: dict = {}
    # keys come from the window OR from the terminal this was started in (no window focus needed)
    tty_fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    saved_tty = termios.tcgetattr(tty_fd) if tty_fd is not None else None
    if tty_fd is not None:
        tty.setcbreak(tty_fd)

    def terminal_key():
        if tty_fd is None:
            return 255
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return ord(sys.stdin.read(1)) if r else 255
    print(f"{len(data['picks'])} picks on file. jog: q/a w/s e/d r/f t/g o/p ; save: b 1 2 3 ; 4 air, 0 rest, 7 8 9 plates ; u undo ; x quit")
    while True:
        color, depth = cam.read_rgbd()
        bgr = cv2.cvtColor(color.data, cv2.COLOR_RGB2BGR); view = bgr.copy()
        blob = finder.find(depth.data)
        if blob:
            x, y, w, h, hm, ang = blob; cv2.rectangle(view, (x, y), (x + w, y + h), (0, 220, 0), 2)
        for p in data["picks"]:
            cv2.circle(view, (int(p["px"][0]), int(p["px"][1])), 5, (255, 120, 0), -1)
        st = " ".join(k for k in ("px", "above", "pick", "close") if k in pending)
        cv2.putText(view, f"picks {len(data['picks'])} pending: {st} bowls {sorted(data['bowls'])}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(view, " ".join(f"{n}:{v:.0f}" for n, v in zip(NAMES, pose)), (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("jog teach", view)
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            k = terminal_key()
        if k == 255:
            continue
        if k in JOG:
            j, s = JOG[k]
            pose[j] = float(np.clip(pose[j] + s * a.step, 0 if j == 5 else -100, 100))
            robot.send_action(pose); time.sleep(0.03)
            print(f"  {NAMES[j]} -> {pose[j]:.0f}", flush=True); continue
        print(f"  key {chr(k) if 32 <= k < 127 else k}", flush=True)
        if k == ord("x"):
            break
        if k == ord("b"):
            if not blob:
                print("no brick seen; brick in the box, arm parked, hand out"); continue
            x, y, w, h, hm, ang = blob; pending["px"] = [x + w / 2, y + h / 2]; pending["angle"] = ang
            print("brick at px", pending["px"], "height", round(hm), "mm; now jog above it and press 1")
        elif k == ord("1"):
            pending["above"] = pose.tolist(); print("above saved; jog down around the brick, press 2")
        elif k == ord("2"):
            pending["pick"] = pose.tolist(); print("pick saved; press p until the jaws grip, then 3")
        elif k == ord("3"):
            pending["close"] = float(pose[5]); data["closed_gripper"] = float(pose[5])
            if all(key in pending for key in ("px", "above", "pick", "close")):
                data["picks"].append({"px": pending["px"], "angle": pending["angle"], "above": pending["above"], "pick": pending["pick"],
                                      "closed_gripper": pending["close"], "t": time.time()})
                print(f"pick #{len(data['picks'])} saved; jog back up (w) and park, next brick"); pending = {}
            else:
                print("press b, 1, 2 before 3")
        elif k == ord("4"):
            data["closed_empty"] = float(pose[5]); print("closed on air =", round(float(pose[5]), 1))
        elif k == ord("0"):
            data["rest"] = pose.tolist(); print("rest saved")
        elif k in (ord("7"), ord("8"), ord("9")):
            name = {ord("7"): "accept", ord("8"): "reject", ord("9"): "review"}[k]; data["bowls"][name] = pose.tolist(); print("plate", name, "saved")
        elif k == ord("u") and data["picks"]:
            data["picks"].pop(); print("undone")
        out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(data, indent=1))
    if saved_tty is not None:
        termios.tcsetattr(tty_fd, termios.TCSADRAIN, saved_tty)
    robot.disconnect(); cv2.destroyAllWindows()
    print("saved", out, "picks", len(data["picks"]), "bowls", sorted(data["bowls"]), "rest", data["rest"] is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
