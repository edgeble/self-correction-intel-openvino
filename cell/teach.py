#!/usr/bin/env python3
"""Show the arm its picks and drops by hand. No policy, no kinematics: the mover replays what you showed.

    cd ~/erh/physical-ai-studio/application/backend
    .venv/bin/python <repo>/cell/teach.py --port /dev/ttyACM0 --calibration <repo>/data/follower.json --out <repo>/data/taught.json

Torque is OFF: the arm is free, you move it by hand. The window shows the CHECK camera with the
brick's place from depth. For each shown pick, four keys, in this order:
    b   "brick": the brick is on its spot, the arm is parked away, your hand is out: press b   (the brick's pixel is read NOW)
    a   "above": hold the open gripper 5 cm above the brick, pointing straight down, press a
    p   "pick":  lower the open gripper around the brick, press p
    c   "close": close the jaws on the brick by hand, press c            (records the closed gripper value)
    e   "empty": close the jaws fully on nothing, press e once           (the closed-on-air value: HELD = jaws stopped before this)
    r   "rest":  the parked pose, press r once
    1 2 3  bowls: hold the gripper above bowl 1 (ACCEPT), 2 (REJECT), 3 (REVIEW), press the number
    u   undo the last pick,  q  save and quit

Do 20 picks in four rows of five over the pick zone, different bricks and turns. The file holds, per
pick: the brick's pixel and angle from the CHECK camera and the two joint vectors (above, pick), plus
the closed gripper value, the rest pose and the three bowl poses. Joint values are the plugin's
normalized units (body -100..100, gripper 0..100), which is what send_action takes.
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
    ap.add_argument("--port", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", default="data/taught.json")
    ap.add_argument("--serial", default=None)
    a = ap.parse_args()

    from physicalai_so101_plugin import SO101

    robot = SO101(port=a.port, calibration=a.calibration, role="leader")   # leader role = torque off
    robot.connect()
    cam = open_realsense(a.serial)
    finder = BlobFinder()
    out = Path(a.out)
    data = json.loads(out.read_text()) if out.exists() else {"picks": [], "bowls": {}, "rest": None, "closed_gripper": None, "closed_empty": None}
    pending: dict = {}
    print(f"{len(data['picks'])} picks on file. keys: b brick, a above, p pick, c close, e closed on air, r rest, 1/2/3 bowls, u undo, q save+quit")

    def joints() -> list[float]:
        return [float(x) for x in robot.get_observation().joint_positions]

    while True:
        color, depth = cam.read_rgbd()
        bgr = cv2.cvtColor(color.data, cv2.COLOR_RGB2BGR)
        blob = finder.find(depth.data)
        view = bgr.copy()
        if blob:
            x, y, w, h, hm, ang = blob
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 220, 0), 2)
        for i, p in enumerate(data["picks"]):
            cv2.circle(view, (int(p["px"][0]), int(p["px"][1])), 5, (255, 120, 0), -1)
        st = " ".join(k for k in ("px", "above", "pick", "close") if k in pending)
        cv2.putText(view, f"picks {len(data['picks'])}  pending: {st}  bowls {sorted(data['bowls'])}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("teach", view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("b"):
            if not blob:
                print("no brick seen in depth; move it into the pick zone, hand and arm away"); continue
            x, y, w, h, hm, ang = blob
            pending["px"] = [x + w / 2, y + h / 2]; pending["angle"] = ang
            print("brick at px", pending["px"], "angle", round(ang, 1), "height", round(hm), "mm  (now a, p, c)")
        elif k == ord("a"):
            pending["above"] = joints(); print("above", np.round(pending["above"], 1))
        elif k == ord("p"):
            if "px" not in pending:
                if not blob:
                    print("no brick seen in depth; press b first with the arm away"); continue
                x, y, w, h, hm, ang = blob
                pending["px"] = [x + w / 2, y + h / 2]; pending["angle"] = ang
                print("WARNING: pixel read with the arm in view; better press b first next time")
            pending["pick"] = joints(); print("pick", np.round(pending["pick"], 1))
        elif k == ord("c"):
            j = joints(); pending["close"] = j[5]; data["closed_gripper"] = j[5]
            if all(key in pending for key in ("px", "above", "pick", "close")):
                data["picks"].append({"px": pending["px"], "angle": pending["angle"], "above": pending["above"],
                                      "pick": pending["pick"], "closed_gripper": pending["close"], "t": time.time()})
                print(f"pick #{len(data['picks'])} saved"); pending = {}
            else:
                print("press b, a, p before c")
        elif k == ord("e"):
            data["closed_empty"] = joints()[5]; print("closed on air =", round(data["closed_empty"], 1))
        elif k == ord("r"):
            data["rest"] = joints(); print("rest saved")
        elif k in (ord("1"), ord("2"), ord("3")):
            name = {ord("1"): "accept", ord("2"): "reject", ord("3"): "review"}[k]
            data["bowls"][name] = joints(); print("bowl", name, "saved")
        elif k == ord("u") and data["picks"]:
            data["picks"].pop(); print("undone")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1))
    robot.disconnect(); cv2.destroyAllWindows()
    print("saved", out, "picks", len(data["picks"]), "bowls", sorted(data["bowls"]), "rest", data["rest"] is not None,
          "closed on brick", data.get("closed_gripper"), "closed on air", data.get("closed_empty"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
