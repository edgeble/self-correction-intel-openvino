#!/usr/bin/env python3
"""Read the SO-101 calibration Studio wrote into the servos, save it as the JSON the runtime plugin loads.

    cd ~/erh/physical-ai-studio/application/backend
    .venv/bin/python <repo>/cell/calib_from_board.py --port /dev/ttyACM0 --out <repo>/data/follower.json

Studio's SO101 wizard stores the range of each joint in the motor EEPROM (its setup worker
calls bus.write_calibration and reads it back with bus.read_calibration). This script does the
read-back with the same LeRobot bus class and writes {name: {id, drive_mode, homing_offset,
range_min, range_max}}, which physicalai_so101_plugin.SO101Calibration.from_path reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lerobot.motors.feetech.feetech import FeetechMotorsBus
    from lerobot.motors.motors_bus import Motor, MotorNormMode

    body, grip = MotorNormMode.RANGE_M100_100, MotorNormMode.RANGE_0_100
    motors = {
        "shoulder_pan": Motor(1, "sts3215", body),
        "shoulder_lift": Motor(2, "sts3215", body),
        "elbow_flex": Motor(3, "sts3215", body),
        "wrist_flex": Motor(4, "sts3215", body),
        "wrist_roll": Motor(5, "sts3215", body),
        "gripper": Motor(6, "sts3215", grip),
    }
    bus = FeetechMotorsBus(port=a.port, motors=motors)
    bus.connect(handshake=False)
    try:
        cal = bus.read_calibration()
    finally:
        bus.disconnect()
    out = {}
    for name, c in cal.items():
        out[name] = {"id": int(c.id), "drive_mode": int(c.drive_mode), "homing_offset": int(c.homing_offset),
                     "range_min": int(c.range_min), "range_max": int(c.range_max)}
        print(f"{name:14s} id {c.id}  range {c.range_min:5d}..{c.range_max:5d}  homing {c.homing_offset}")
    bad = [n for n, v in out.items() if v["range_max"] - v["range_min"] < 50]
    if bad:
        print("WARNING: no usable range on", bad, "- run Studio's calibration wizard first")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
