"""The mover: an ActionSource for the PhysicalAI runtime that replays shown picks, with the gate in it.

It is not a model. From the taught file it fits a map from the brick's pixel to the two joint
vectors (above, pick) by inverse-distance weighting over the shown picks, then plays a sequence:

    REST -> ABOVE -> (gate CLOSE) -> PICK -> CLOSE -> LIFT -> (HELD?) -> BOWL -> (gate OPEN) -> OPEN -> ABOVE_BOWL -> REST

Every target is reached by linear interpolation over `ticks` runtime ticks. At the two gates the
mover asks the Gate; HOLD keeps the arm where it is and looks again, FLIP re-targets, REFUSE
(NOVEL) returns to rest. The runtime calls update() at `fps`; camera frames come with it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

GRIPPER = 5          # index of the gripper in the SO-101 joint order
OPEN = 100.0         # normalized gripper open (plugin units 0..100)


class Mover:
    def __init__(self, taught: str | Path, gate=None, ledger=None, fps: int = 30,
                 move_s: float = 1.2, settle_s: float = 0.4, judge: bool = True):
        d = json.loads(Path(taught).read_text())
        self.picks = d["picks"]; self.bowls = d["bowls"]; self.rest = np.array(d["rest"], dtype=np.float32)
        self.closed_brick = float(d.get("closed_gripper") or 20.0)     # jaws stopped by a brick
        self.closed = float(d.get("closed_empty") if d.get("closed_empty") is not None else self.closed_brick)
        # the jaws are commanded to the closed-on-air value: with a brick between them they stop at the
        # brick's width, which is how HELD is read from the gripper's own position
        if not self.picks or not self.rest.size or not self.bowls:
            raise ValueError("taught file needs picks, bowls and rest")
        self.gate, self.ledger, self.judge_on = gate, ledger, judge
        self.fps, self.move_ticks, self.settle_ticks = fps, max(2, int(move_s * fps)), max(1, int(settle_s * fps))
        self.state = "REST"; self.target = self.rest.copy(); self.start = self.rest.copy(); self.t = 0
        self.plan: list = []; self.current = None; self.jobs: list = []
        self.last_action = self.rest.copy()
        self.brick = None       # the current job: {"px": (u,v), "angle": a, "label": "good|defect|review", "id": str}

    # ---- the map from pixel to joints, from the shown picks -------------------------------
    def fit(self, px, key: str) -> np.ndarray:
        pts = np.array([p["px"] for p in self.picks], dtype=np.float32)
        d = np.linalg.norm(pts - np.array(px, dtype=np.float32), axis=1)
        if d.min() < 1.0:
            return np.array(self.picks[int(d.argmin())][key], dtype=np.float32)
        k = min(4, len(self.picks)); idx = np.argsort(d)[:k]
        w = 1.0 / (d[idx] ** 2)
        js = np.array([self.picks[i][key] for i in idx], dtype=np.float32)
        return (w[:, None] * js).sum(0) / w.sum()

    # ---- jobs --------------------------------------------------------------------------------
    def add_job(self, brick: dict) -> None:
        """brick: {"id", "px", "angle", "label"} with label accept|reject|review (the bowl)."""
        self.jobs.append(brick)

    def _plan_for(self, brick: dict) -> list:
        above = self.fit(brick["px"], "above"); pick = self.fit(brick["px"], "pick")
        above[GRIPPER] = OPEN; pick[GRIPPER] = OPEN
        closed = pick.copy(); closed[GRIPPER] = self.closed
        lifted = above.copy(); lifted[GRIPPER] = self.closed
        bowl = np.array(self.bowls[brick["label"]], dtype=np.float32); bowl[GRIPPER] = self.closed
        bowl_open = bowl.copy(); bowl_open[GRIPPER] = OPEN
        return [("ABOVE", above), ("GATE_CLOSE", pick), ("PICK", pick), ("CLOSE", closed), ("LIFT", lifted),
                ("HELD", lifted), ("BOWL", bowl), ("GATE_OPEN", bowl), ("OPEN", bowl_open), ("REST", self.rest.copy())]

    # ---- the runtime seam --------------------------------------------------------------------
    def connect(self, *, bus, session_id: str) -> None:
        self.session = session_id

    def disconnect(self) -> None:
        pass

    def _go(self, name: str, target: np.ndarray) -> None:
        self.state, self.start, self.target, self.t = name, self.last_action.copy(), target.astype(np.float32), 0

    def update(self, robot_state, camera_frames, step: int) -> np.ndarray:
        if self.state == "REST" and not self.plan and self.jobs:
            self.brick = self.jobs.pop(0); self.plan = self._plan_for(self.brick)
            self._go(*self.plan.pop(0))
        if self.state == "REST" and not self.plan:
            self.last_action = self.rest.copy(); return self.last_action
        # move toward target
        self.t += 1
        a = min(1.0, self.t / self.move_ticks)
        self.last_action = (self.start + (self.target - self.start) * a).astype(np.float32)
        if a < 1.0 or self.t < self.move_ticks + self.settle_ticks:
            return self.last_action
        # arrived and settled: gates and next step
        nxt = self.plan[0][0] if self.plan else None
        if nxt in ("GATE_CLOSE", "GATE_OPEN") and self.gate is not None and self.judge_on:
            verdict = self.gate.check(nxt, self.brick, robot_state, camera_frames)
            if verdict.kind == "HOLD":
                self.t = self.move_ticks            # stay, look again next tick
                return self.last_action
            if verdict.kind == "NOVEL":             # refuse: nothing is there, or not a bowl
                self.plan = [("REST", self.rest.copy())]
            elif verdict.kind == "FLIP":
                if nxt == "GATE_CLOSE":             # the brick is elsewhere: re-plan from the new pixel
                    self.brick = {**self.brick, "px": verdict.new_px}
                    self.plan = self._plan_for(self.brick)
                else:                               # the bowl under the jaws is the wrong one
                    self.brick = {**self.brick, "label": verdict.label}
                    self.plan = [s for s in self._plan_for(self.brick) if s[0] in ("BOWL", "GATE_OPEN", "OPEN", "REST")]
            else:
                self.plan.pop(0)                    # confirmed: the gate step is done
        elif nxt in ("GATE_CLOSE", "GATE_OPEN"):
            self.plan.pop(0)                        # judge off: no check
        elif nxt == "HELD" and self.gate is not None:
            held = self.gate.held(robot_state, camera_frames, self.brick, judge=self.judge_on,
                                  closed_empty=self.closed, closed_brick=self.closed_brick)
            self.plan.pop(0)
            if not held and self.judge_on:          # open, look again, pick again
                self.plan = self._plan_for(self.brick)
        if self.plan:
            self._go(*self.plan.pop(0))
        else:
            self.state = "REST"
        return self.last_action
