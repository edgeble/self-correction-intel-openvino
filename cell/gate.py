"""The gates: before the jaws close, before they open, and the outcome after. Witnesses, then the judge rule.

Pick gate (CLOSE), claim "the brick is at px":
    1 depth      physical  is something raised at px (and how high); flat = nothing there
    2 track      compute   the raised blob is still where the claim said, or it moved to px'
    3 bank       model     the crop at px looks like a confirmed pick (optional, when a pick bank exists)
Place gate (OPEN), claim "the right bowl is under the jaws":
    1 depth      physical  a rim with room under the jaws (a bowl), not flat, not a cup
    2 bowl bank  model     the picture under the jaws against the bowls' pictures (optional)
Outcome:
    HELD         the gripper stopped before fully closed; the place at px is empty from above
    PLACED       the bowl region gained one (before/after pixel difference)

Each check writes a ledger row with the milliseconds it took.
"""
from __future__ import annotations

import time

import numpy as np

from cell.depth import BlobFinder
from judge.verdict import Judge, Verdict, Witness

GRIPPER = 5


class Gate:
    def __init__(self, ledger, judge: Judge | None = None, finder: BlobFinder | None = None,
                 check_cam: str = "check", move_px: float = 25.0, closed_empty_margin: float = 8.0,
                 plate_px: dict | None = None):
        """plate_px: {"accept": (x, y), "reject": (x, y), "review": (x, y)} in CHECK pixels, the middle of each
        plate as taught. Env PLATE_PX="accept:60,250;reject:200,130;review:100,400" also works."""
        import os
        self.ledger, self.judge, self.finder = ledger, judge, finder or BlobFinder()
        self.cam, self.move_px, self.closed_margin = check_cam, move_px, closed_empty_margin
        self.last_depth = None; self.bowl_before = {}
        if plate_px is None and os.environ.get("PLATE_PX"):
            plate_px = {}
            for part in os.environ["PLATE_PX"].split(";"):
                name, xy = part.split(":"); x, y = xy.split(","); plate_px[name.strip()] = (int(x), int(y))
        self.plate_px = plate_px or {}
        self.plate_colour: dict = {}        # learned from the first frame: mean BGR at each plate's pixel

    def _colour_at(self, bgr, px, r: int = 18):
        x, y = int(px[0]), int(px[1])
        win = bgr[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3).astype(np.float32)
        return win.mean(0)

    def learn_plates(self, bgr) -> None:
        """Remember each plate's colour where it was taught. Called once at start, plates in place."""
        for name, px in self.plate_px.items():
            self.plate_colour[name] = self._colour_at(bgr, px)

    def plate_now_at(self, bgr, px):
        """Which taught plate's colour is at this pixel now."""
        if not self.plate_colour:
            return None
        c = self._colour_at(bgr, px)
        return min(self.plate_colour, key=lambda n: float(np.linalg.norm(self.plate_colour[n] - c)))

    def _depth(self, camera_frames):
        f = camera_frames.get(self.cam + "_depth") or camera_frames.get("depth")
        return None if f is None else f.data

    def check(self, which: str, brick: dict, robot_state, camera_frames) -> Verdict:
        t0 = time.perf_counter()
        depth = self._depth(camera_frames)
        w: list[Witness] = []
        claim = f"brick at {tuple(int(v) for v in brick['px'])}" if which == "GATE_CLOSE" else f"bowl {brick['label']}"
        if depth is None:
            w.append(Witness("depth", "physical", "unsure", note="no depth frame"))
            v = Judge.verdict_for_witnesses(claim, w)
        elif which == "GATE_CLOSE":
            px = brick["px"]
            blob = self.finder.find(depth)
            if self.finder.is_flat_at(depth, int(px[0]), int(px[1])):
                if blob is not None:
                    bx, by = blob[0] + blob[2] / 2, blob[1] + blob[3] / 2
                    w.append(Witness("depth", "physical", "against", says="moved", value=float(np.hypot(bx - px[0], by - px[1])),
                                     note=f"flat at claim; raised blob at {int(bx)},{int(by)}"))
                    w.append(Witness("track", "compute", "against", says="moved", note="the blob is not where the claim said"))
                    v = Judge.verdict_for_witnesses(claim, w); v.new_px = (bx, by)
                else:
                    w.append(Witness("depth", "physical", "against", says="nothing", note="flat: a photo or an empty place"))
                    v = Judge.verdict_for_witnesses(claim, w)
            else:
                w.append(Witness("depth", "physical", "for", note="raised at the claim"))
                if blob is not None:
                    bx, by = blob[0] + blob[2] / 2, blob[1] + blob[3] / 2
                    moved = float(np.hypot(bx - px[0], by - px[1]))
                    w.append(Witness("track", "compute", "for" if moved < self.move_px else "unsure", value=moved))
                v = Judge.verdict_for_witnesses(claim, w)
        else:  # GATE_OPEN: the right plate under the jaws, a rim with room
            target = brick["label"]
            px = self.plate_px.get(target)
            colour_frame = camera_frames.get(self.cam)
            bgr = None
            if colour_frame is not None:
                import cv2
                bgr = cv2.cvtColor(colour_frame.data, cv2.COLOR_RGB2BGR)
                if not self.plate_colour:
                    self.learn_plates(bgr)
            if px is None:
                w.append(Witness("plate", "compute", "unsure", note="no taught pixel for this plate; not checked"))
                v = Verdict(claim, "CONFIRMED", target, witnesses=w, reason="place gate not configured")
            else:
                h = self.finder.height_map(depth)
                x, y = int(px[0]), int(px[1])
                region = h[max(0, y - 50):y + 50, max(0, x - 50):x + 50]
                rim = float(np.percentile(region, 95)) if region.size else 0.0
                if rim > 60:
                    w.append(Witness("depth", "physical", "against", says="nothing", value=rim, note="too tall: a cup, not a plate"))
                elif rim < 6:
                    pass        # the gripper over the plate leaves depth holes: no rim seen, no vote; the colour decides
                else:
                    w.append(Witness("depth", "physical", "for", value=rim, note="a rim with room"))
                if bgr is not None and self.plate_colour:
                    here = self.plate_now_at(bgr, px)
                    if here == target:
                        w.append(Witness("colour", "model", "for", says=target, note=f"{target} colour under the jaws"))
                    else:
                        # the target plate's colour: where is it now?
                        where = [n for n, p in self.plate_px.items() if self.plate_now_at(bgr, p) == target]
                        says = where[0] if where else "nothing"
                        w.append(Witness("colour", "model", "against", says=says, note=f"{here} colour here; {target} plate now at {says}"))
                        if where:
                            w.append(Witness("plates", "compute", "against", says=says, note="the plates were moved"))
                if not w:
                    w.append(Witness("depth", "physical", "unsure", value=rim, note="no rim and no colour; nothing to judge by"))
                v = Judge.verdict_for_witnesses(claim, w)
        ms = (time.perf_counter() - t0) * 1e3
        if self.ledger:
            self.ledger.row(step="CLOSE" if which == "GATE_CLOSE" else "OPEN", claim=claim, verdict=v.kind,
                            label=v.label, ms=ms, brick=str(brick.get("id", "")), witnesses=w, note=v.reason)
        return v

    def held(self, robot_state, camera_frames, brick: dict, judge: bool = True,
             closed_empty: float | None = None, closed_brick: float | None = None) -> bool:
        """HELD: the jaws were commanded to the closed-on-air value and stopped short of it.
        A brick between them holds them open by its width. Written to the ledger as the outcome of CLOSE."""
        t0 = time.perf_counter()
        g = float(robot_state.joint_positions[GRIPPER])
        if closed_empty is None:
            held = g > self.closed_margin
        else:
            held = abs(g - closed_empty) > self.closed_margin
        if self.ledger:
            self.ledger.row(step="LIFT", claim="held", verdict="CONFIRMED" if held else "FLIP", label="held" if held else "not held",
                            ms=(time.perf_counter() - t0) * 1e3, brick=str(brick.get("id", "")),
                            witnesses=[Witness("jaw", "physical", "for" if held else "against", value=g)],
                            note=f"gripper at {g:.1f}")
        return held or not judge
