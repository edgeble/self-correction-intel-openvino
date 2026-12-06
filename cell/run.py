#!/usr/bin/env python3
"""The cell: see a brick, judge the claim, pick it, place it, write the row. Judge on or off.

    cd ~/erh/physical-ai-studio/application/backend
    .venv/bin/python <repo>/cell/run.py --port /dev/ttyACM0 --calibration data/follower.json \
        --taught data/taught.json --anomalib models/anomalib/weights/openvino/model.xml \
        --bank judge/banks/bricks --judge on --run runs/round2

Loop: the CHECK camera finds a brick in the pick zone (depth blob); Anomalib says good or defect
(the WHAT claim); the judge checks it with the bank (CONFIRMED, FLIP, HOLD, ABSTAIN, NOVEL); the
label decides the bowl (good -> accept, defect -> reject, abstain/novel -> review); the mover picks
and places it through the gates; the ledger gets every row. 'q' in the window stops; the arm goes to rest.
With --judge off the arm obeys the claims as they are; the gates are skipped; the same rows are written
so the two ledgers can be compared.
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--taught", required=True)
    ap.add_argument("--anomalib", required=True, help="Anomalib OpenVINO model.xml")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--judge", choices=["on", "off"], default="on")
    ap.add_argument("--run", default="runs/" + time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--serial", default=None)
    ap.add_argument("--device", default="CPU", help="OpenVINO device for the embedder: CPU, GPU, NPU")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--headless", action="store_true", help="no window: writes <run>/live.jpg; stop with Ctrl-C or touch <run>/STOP")
    ap.add_argument("--align", action="store_true", help="aim by looking before descending (experimental)")
    ap.add_argument("--snap-px", type=float, default=25.0, help="a brick farther than this from every taught spot is refused")
    a = ap.parse_args()

    from physicalai.runtime import RobotRuntime
    from physicalai_so101_plugin import SO101

    from cell.anomaly import AnomalyClaim
    from cell.depth import BlobFinder, open_realsense
    from cell.gate import Gate
    from cell.mover import Mover
    from judge.verdict import Witness, Judge
    from judge.ledger import Ledger

    judge_on = a.judge == "on"
    ledger = Ledger(a.run, judge_mode=a.judge)
    judge = Judge(a.bank, device=a.device)
    claim = AnomalyClaim(a.anomalib)
    finder = BlobFinder(max_height_mm=45.0)      # a Duplo brick is about 25 mm; the gripper is taller
    gate = Gate(ledger, judge, BlobFinder())
    import os
    roi = tuple(int(v) for v in os.environ["PICK_ROI"].split(",")) if os.environ.get("PICK_ROI") else None
    align_roi = (roi[0] - 80, roi[1] - 120, roi[2] + 160, roi[3] + 160) if roi else None
    mover = Mover(a.taught, gate=gate, ledger=ledger, fps=a.fps, judge=judge_on, align=a.align, align_roi=align_roi, snap_px=a.snap_px)
    cam = open_realsense(a.serial)
    robot = SO101(port=a.port, calibration=a.calibration)

    frames = {}
    stop = threading.Event()

    class Feed:
        """Shares the latest CHECK frames with the mover through the runtime's camera_frames."""
        def update(self):
            color, depth = cam.read_rgbd()
            frames["check"], frames["check_depth"] = color, depth
            return color, depth

    feed = Feed()

    class FrameSource:
        def connect(self, *, bus, session_id): mover.connect(bus=bus, session_id=session_id)
        def disconnect(self): mover.disconnect()
        def update(self, robot_state, camera_frames, step):
            return mover.update(robot_state, dict(frames), step)

    runtime = RobotRuntime(fps=a.fps, robot=robot, action_source=FrameSource())
    worker = threading.Thread(target=lambda: runtime.run(stop_event=stop), daemon=True)
    n = 0; last_seen = 0.0; rest_since = None
    run_dir = Path(a.run); stop_file = run_dir / "STOP"
    headless = a.headless
    with runtime:
        worker.start()
        print("cell running; judge", a.judge, "; q to stop" if not headless else f"; Ctrl-C or touch {stop_file} to stop", flush=True)
        writer = None; last_frame = 0.0; last_line = ""
        try:
          while not stop.is_set():
            if stop_file.exists():
                stop.set(); break
            color, depth = feed.update()
            bgr = cv2.cvtColor(color.data, cv2.COLOR_RGB2BGR)
            view = bgr.copy()
            blob = finder.find(depth.data)
            if mover.state == "REST" and not mover.plan:
                rest_since = rest_since or time.monotonic()
            else:
                rest_since = None
            idle = rest_since is not None and time.monotonic() - rest_since > 3.0     # the hand is out of the picture by then
            if blob and idle and not mover.jobs and time.monotonic() - last_seen > 3.0:
                x, y, w, h, hm, ang = blob
                cx, cy, s = x + w // 2, y + h // 2, a.crop // 2
                if judge_on and not (15.0 <= hm <= 40.0):
                    # the physical witness before the eye: a Duplo brick stands 25 mm; a cup or a hand does not
                    n += 1
                    ledger.row(step="SEE", claim="brick", verdict="NOVEL", label="not a brick", ms=0.0, brick=f"b{n}",
                               witnesses=[Witness("depth", "physical", "against", says="nothing", value=float(hm),
                                                  note=f"{hm:.0f} mm tall; a brick is 25 mm")],
                               note="depth says this is not a brick; refused, a person decides")
                    print(f"b{n}: depth says {hm:.0f} mm tall, a brick is 25 mm -> NOVEL -> refused", flush=True)
                    last_line = f"b{n}: {hm:.0f} mm tall, not a brick -> NOVEL -> refused"
                    last_seen = time.monotonic()
                    cv2.rectangle(view, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    continue
                crop = bgr[max(0, cy - s):cy + s, max(0, cx - s):cx + s]
                t0 = time.perf_counter(); label, score, _ = claim(crop); ms_claim = (time.perf_counter() - t0) * 1e3
                t0 = time.perf_counter(); v = judge.judge_what(label, crop, score) if judge_on else None; ms_judge = (time.perf_counter() - t0) * 1e3
                final = v.label if v else label
                kind = v.kind if v else "CONFIRMED"
                bowl = {"good": "accept", "defect": "reject"}.get(final, "review")
                if kind in ("ABSTAIN", "NOVEL"):
                    bowl = "review"
                if kind == "HOLD":
                    last_seen = time.monotonic() - 1.0   # look again soon
                    print(f"HOLD: {v.reason}", flush=True)
                else:
                    n += 1
                    ledger.row(step="SEE", claim=label, verdict=kind, label=final, ms=ms_claim + ms_judge, brick=f"b{n}",
                               distance=v.distance if v else -1, margin=v.margin if v else -1,
                               witnesses=v.witnesses if v else [], note=f"anomalib {score:.3f} in {ms_claim:.0f} ms")
                    (run_dir / "crops").mkdir(exist_ok=True); cv2.imwrite(str(run_dir / "crops" / f"b{n}_{label}_{kind}.png"), crop)
                    near = mover.nearest((cx, cy)); dist = float(np.hypot(near["px"][0] - cx, near["px"][1] - cy))
                    if dist > a.snap_px and not a.align:
                        ledger.row(step="FIND", claim=f"brick at ({cx}, {cy})", verdict="NOVEL", label="no taught pick here", ms=0.0, brick=f"b{n}",
                                   note=f"nearest taught spot {dist:.0f} px away; put the brick on a dot")
                        print(f"b{n}: no taught pick within {a.snap_px:.0f} px (nearest {dist:.0f} px); put the brick on a dot", flush=True)
                        last_line = f"b{n}: {label} -> {kind}; off the spot by {dist:.0f} px -> refused"
                    else:
                        mover.add_job({"id": f"b{n}", "px": (cx, cy), "angle": ang, "label": bowl})
                    print(f"b{n}: claim {label} ({score:.2f}) -> {kind} -> {final} -> {bowl}   {ms_claim:.0f}+{ms_judge:.0f} ms   {v.reason if v else ''}", flush=True)
                    last_line = f"b{n}: {label} -> {kind} -> {bowl}  {ms_claim + ms_judge:.0f} ms"
                    last_seen = time.monotonic()
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 220, 0), 2)
            for i, pk in enumerate(mover.picks):                       # the taught spots, for placing by the screen
                cv2.circle(view, (int(pk["px"][0]), int(pk["px"][1])), int(a.snap_px), (255, 160, 0), 1)
                cv2.putText(view, str(i + 1), (int(pk["px"][0]) - 5, int(pk["px"][1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)
            c = ledger.counts()
            cv2.putText(view, f"judge {a.judge}  rows {c.get('rows', 0)}  state {mover.state}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y0 = 50
            for k in sorted(c):
                if ":" in k:
                    cv2.putText(view, f"{k} {c[k]}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1); y0 += 18
            if last_line:
                cv2.putText(view, last_line[:70], (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(run_dir / "view.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (view.shape[1], view.shape[0]))
            if time.monotonic() - last_frame >= 1.0 / 15:
                writer.write(view); last_frame = time.monotonic()
            if headless:
                cv2.imwrite(str(run_dir / "live.jpg"), view); time.sleep(0.05)
            else:
                try:
                    cv2.imshow("cell", view)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        stop.set()
                except cv2.error:
                    headless = True; print("no window support here; running headless, live view in", run_dir / "live.jpg", flush=True)
        except KeyboardInterrupt:
            print("stopping", flush=True)
        finally:
            stop.set(); worker.join(timeout=10)
    if writer is not None:
        writer.release(); print("video written to", Path(a.run) / "view.mp4")
    ledger.close(); cv2.destroyAllWindows()
    print("rows written to", Path(a.run) / "ledger.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
