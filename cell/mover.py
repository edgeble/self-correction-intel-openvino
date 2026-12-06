"""The mover: an ActionSource for the PhysicalAI runtime that replays shown picks, aims by looking, and
carries the two gates in it.

It is not a model. From the taught file it takes the nearest shown pick as a rough pose above the brick,
then ALIGNS by looking from above (cell/align.py): the gripper is found in the depth picture and nudged
over the brick, so a hand-taught pose that is a few units off still ends on the brick. Then:

    REST -> ABOVE -> ALIGN... -> (gate CLOSE) -> PICK -> CLOSE -> LIFT -> (HELD?) -> CARRY -> BOWL -> (gate OPEN) -> OPEN -> REST

Every target is reached by linear interpolation over `move_ticks` runtime ticks. At the two gates the
mover asks the Gate; HOLD keeps the arm where it is and looks again, FLIP re-targets, REFUSE
(NOVEL) returns to rest. The runtime calls update() at `fps`; camera frames come with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cell.align import Aligner

GRIPPER = 5          # index of the gripper in the SO-101 joint order
OPEN = 65.0          # jaws open as taught: the moving jaw sweeps low, at brick height (100 lifts it over the brick)


class Mover:
    def __init__(self, taught: str | Path, gate=None, ledger=None, fps: int = 30,
                 move_s: float = 1.2, settle_s: float = 0.4, judge: bool = True, align: bool = False,
                 align_roi: tuple | None = None, snap_px: float = 25.0):
        d = json.loads(Path(taught).read_text())
        self.picks = d["picks"]; self.bowls = d["bowls"]; self.rest = np.array(d["rest"], dtype=np.float32)
        self.closed_brick = float(d.get("closed_gripper") or 20.0)     # jaws stopped by a brick
        self.closed = float(d.get("closed_empty") if d.get("closed_empty") is not None else self.closed_brick)
        if not self.picks or not self.rest.size or not self.bowls:
            raise ValueError("taught file needs picks, bowls and rest")
        self.gate, self.ledger, self.judge_on = gate, ledger, judge
        self.aligner = Aligner(roi=align_roi) if align else None
        self.fps, self.move_ticks, self.settle_ticks = fps, max(2, int(move_s * fps)), max(1, int(settle_s * fps))
        self.state = "REST"; self.target = self.rest.copy(); self.start = self.rest.copy(); self.t = 0
        self.plan: list = []; self.jobs: list = []
        self.last_action = self.rest.copy()
        self.brick = None
        self.holds = 0; self.max_holds = 8
        self.repicks = 0; self.max_repicks = 2
        self.al: dict = {}
        self.snap_px = snap_px

    def nearest(self, px) -> dict:
        pts = np.array([p["px"] for p in self.picks], dtype=np.float32)
        d = np.linalg.norm(pts - np.array(px, dtype=np.float32), axis=1)
        return self.picks[int(d.argmin())]

    def add_job(self, brick: dict) -> None:
        self.jobs.append(brick)

    def _tail(self, above: np.ndarray, pick: np.ndarray, label: str) -> list:
        above = above.copy(); pick = pick.copy()
        above[GRIPPER] = OPEN; pick[GRIPPER] = OPEN
        closed = pick.copy(); closed[GRIPPER] = self.closed
        lifted = above.copy(); lifted[GRIPPER] = self.closed
        carry = self.rest.copy(); carry[GRIPPER] = self.closed
        bowl = np.array(self.bowls[label], dtype=np.float32); bowl[GRIPPER] = self.closed
        bowl_open = bowl.copy(); bowl_open[GRIPPER] = OPEN
        up = bowl_open.copy()                                           # straight up from the plate before going home:
        up[1] = bowl_open[1] + 0.5 * (self.rest[1] - bowl_open[1])      # half way to the parked lift and elbow,
        up[2] = bowl_open[2] + 0.5 * (self.rest[2] - bowl_open[2])      # pan and wrist unchanged, so nothing sweeps the plate
        return [("GATE_CLOSE", pick), ("PICK", pick), ("CLOSE", closed), ("LIFT", lifted), ("HELD", lifted),
                ("CARRY", carry), ("BOWL", bowl), ("GATE_OPEN", bowl), ("OPEN", bowl_open), ("UP", up), ("REST", self.rest.copy())]

    def _plan_for(self, brick: dict) -> list:
        p = self.nearest(brick["px"])
        above = np.array(p["above"], dtype=np.float32); pick = np.array(p["pick"], dtype=np.float32)
        above[GRIPPER] = OPEN
        delta = pick - above
        frac = 0.5             # aim half way down: less parallax, jaws still clear of the table
        low = above + frac * delta; low[GRIPPER] = OPEN
        self.al = {"delta": delta, "frac": frac, "base": low.copy(), "iter": 0, "phase": "M0"}
        steps = [("GATE_CLOSE", above), ("ABOVE", above)]      # the gate looks while the view is clear
        steps += [("ALIGN", low)] if self.aligner is not None else []
        return steps + [s for s in self._tail(above, pick, brick["label"]) if s[0] != "GATE_CLOSE"]

    def connect(self, *, bus, session_id: str) -> None:
        self.session = session_id

    def disconnect(self) -> None:
        pass

    def _go(self, name: str, target: np.ndarray) -> None:
        self.state, self.start, self.target, self.t = name, self.last_action.copy(), target.astype(np.float32), 0

    def _depth(self, camera_frames):
        f = camera_frames.get("check_depth") or camera_frames.get("depth")
        return None if f is None else f.data

    def _align_step(self, camera_frames) -> bool:
        A = self.aligner; al = self.al
        depth = self._depth(camera_frames)
        g = A.gripper_px(depth) if depth is not None else None
        ph = al["phase"]
        if g is None and ph in ("M0", "PAN", "REACH", "STEP"):
            print("[align] gripper not seen from above; using the taught pose as is", flush=True)
            return self._align_finish()
        if ph == "M0":
            al["g0"] = g
            if A.J is None:
                al["phase"] = "PAN"; self._go("ALIGN", A.apply(al["base"], A.probe, 0.0)); return False
            al["phase"] = "STEP"; return self._align_correct(g)
        if ph == "PAN":
            al["g_pan"] = g; al["phase"] = "BACK1"; self._go("ALIGN", al["base"]); return False
        if ph == "BACK1":
            A.set_jacobian(al["g0"], al["g_pan"])
            print(f"[align] pixels per pan unit: {None if A.J is None else round(float(A.J[0, 0]), 2)}", flush=True)
            al["phase"] = "STEP"; return self._align_correct(g)
        if ph == "STEP":
            return self._align_correct(g)
        return self._align_finish()

    def _align_correct(self, g) -> bool:
        A = self.aligner; al = self.al
        d, err = A.correction(g, self.brick["px"])
        if self.ledger:
            self.ledger.row(step="AIM", claim="gripper over brick", verdict="CONFIRMED" if err <= A.tol else "FLIP",
                            label=f"{err:.0f} px off", ms=0.0, brick=str(self.brick.get("id", "")),
                            note=f"iteration {al['iter']}; nudge {np.round(d, 1).tolist() if d else 'none'}")
        if d is None or err <= A.tol or al["iter"] >= A.max_iter:
            print(f"[align] done after {al['iter']} nudges, {err:.0f} px off", flush=True)
            return self._align_finish()
        al["iter"] += 1
        al["base"] = A.apply(al["base"], d[0], d[1])
        self._go("ALIGN", al["base"]); return False

    def _align_finish(self) -> bool:
        base = self.al["base"]; delta = self.al["delta"]; frac = self.al["frac"]
        pick = base + (1.0 - frac) * delta          # the rest of the way down from the aimed pose
        above = base - frac * delta                 # the lifted pose over the aimed spot
        self.plan = [s for s in self._tail(above, pick, self.brick["label"]) if s[0] != "GATE_CLOSE"]
        self.state = "AIMED"                         # never re-enter the aim loop for this brick
        return True

    def update(self, robot_state, camera_frames, step: int) -> np.ndarray:
        if self.state == "REST" and not self.plan and self.jobs:
            self.brick = self.jobs.pop(0); self.plan = self._plan_for(self.brick)
            self.holds = 0; self.repicks = 0
            self._go(*self.plan.pop(0))
        if self.state == "REST" and not self.plan:
            self.last_action = self.rest.copy(); return self.last_action
        self.t += 1
        a = min(1.0, self.t / self.move_ticks)
        self.last_action = (self.start + (self.target - self.start) * a).astype(np.float32)
        if a < 1.0 or self.t < self.move_ticks + self.settle_ticks:
            return self.last_action
        try:
            err = np.abs(np.asarray(robot_state.joint_positions, dtype=np.float32) - self.target)
            if err.max() > 6.0:
                print(f"[mover] {self.state}: arm is off its target by {np.round(err, 0).astype(int).tolist()} (joints), max {err.max():.0f}", flush=True)
        except Exception:
            pass
        if self.state == "ALIGN":
            if not self._align_step(camera_frames):
                return self.last_action
            if self.state == "ALIGN":
                self.state = "AIMED"
        nxt = self.plan[0][0] if self.plan else None
        if nxt == "ALIGN":
            self.plan.pop(0); self.al["phase"] = "M0"; self.al["iter"] = 0
            self._go("ALIGN", self.al["base"]); return self.last_action
        if nxt in ("GATE_CLOSE", "GATE_OPEN") and self.gate is not None and self.judge_on:
            verdict = self.gate.check(nxt, self.brick, robot_state, camera_frames)
            if verdict.kind == "HOLD":
                self.holds += 1
                if self.holds <= self.max_holds:
                    self.t = self.move_ticks - self.settle_ticks
                    return self.last_action
                verdict.kind = "NOVEL"; verdict.reason += "; held %d times, asking a person" % self.holds
            if verdict.kind == "NOVEL":
                self.plan = [("REST", self.rest.copy())]
            elif verdict.kind == "FLIP":
                if nxt == "GATE_CLOSE":
                    self.brick = {**self.brick, "px": verdict.new_px}
                    self.plan = self._plan_for(self.brick)
                else:
                    self.brick = {**self.brick, "label": verdict.label}
                    self.plan = [s for s in self._tail(self.al["base"], self.al["base"], self.brick["label"])
                                 if s[0] in ("CARRY", "BOWL", "OPEN", "UP", "REST")]
            else:
                self.plan.pop(0)
        elif nxt in ("GATE_CLOSE", "GATE_OPEN"):
            self.plan.pop(0)
        elif nxt == "HELD" and self.gate is not None:
            held = self.gate.held(robot_state, camera_frames, self.brick, judge=self.judge_on,
                                  closed_empty=self.closed, closed_brick=self.closed_brick)
            self.plan.pop(0)
            if not held and self.judge_on:
                self.repicks += 1
                self.plan = self._plan_for(self.brick) if self.repicks <= self.max_repicks else [("REST", self.rest.copy())]
        if self.plan:
            self._go(*self.plan.pop(0))
        else:
            self.state = "REST"
        return self.last_action
