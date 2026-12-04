# The Zurich plan, final: one cell on their bricks, our judge on top (Fri 4 Dec, 21:30)

Decision: the turntable, the EYE camera, the battery eye model, the lights, the RS485 and FTDI cables and the unit
are out of the challenge entry. They stay in the bag. One laptop, one camera, their arm, their bricks, their
bowls, Anomalib, OpenVINO. Our judge, gates and ledger on top. Nothing else. If everything is done by Sunday
noon, the battery rig may stand beside as an exhibit; it is not planned.

## The cell

| Part | What |
|---|---|
| Camera | the RealSense D415 on the desk mount, straight down, 50 to 60 cm, one fixed view of the pick zone and the bowls |
| Objects | their Lego bricks: perfect and defective as the kickoff rules say; three or four at a time in the pick zone |
| Bins | their bowls: ACCEPT, REJECT, REVIEW |
| Arm | SO-101 clamped at the table edge, pick zone 15 to 20 cm in front of it, bowls beside |
| Laptop | Core Ultra: Anomalib, embedder, judge, gates, ledger, the screen |

## The claims and the witnesses

| Claim | Who | Checked with | If wrong |
|---|---|---|---|
| WHAT: perfect or defective, score, heat map | Anomalib PatchCore, NPU | the bank of confirmed brick crops (frozen ResNet50 on OpenVINO), distance and margin | flip, hold, novel |
| WHERE: the brick's place and turn | the raised blob in depth; Saturday a small YOLO if time | the bank of picks that held; the track since the claim | flip the WHERE, hold, refuse |
| CLOSE: the gripper is on the brick | the arm | depth and the bank at the last look; Saturday the wrist camera | lift, move onto it, close |
| LIFT: held | the arm | jaw position; the place is empty from above | open, look again, pick again |
| OPEN: over the right bowl | the arm | the bowl under the jaws against the bank; depth: a rim with room | go to the right bowl |
| DONE: placed | the arm | the bowl gained one, before and after | flag, hold |

Every row to the ledger: claim, witnesses, verdict, outcome, milliseconds per step.

## The breaks, mapped to the rubric line "robustness to shifted objects and clutter"

| # | The visitor | Without the judge | With the judge |
|---|---|---|---|
| 1 | torch on a good brick | Anomalib says defective, it goes to REJECT | the bank says like a confirmed good one: flip |
| 2 | lamp off | wrong sorts with full confidence | hold, cause: light, look again |
| 3 | an object never seen | a label anyway | novel, REVIEW, a person answers |
| 4 | pushes the brick as the arm comes | the gripper closes beside it, "placed" | the track says moved, the arm stops, goes to the brick |
| 5 | swaps the bowls as the arm carries | the brick lands in the wrong bowl | the gate sees the wrong bowl, the arm goes to the right one |
| 6 | a cup or a hand in the way | the arm goes down anyway | refuse, or hold until it is gone |

Round 1 judge off, round 2 judge on, same bricks, same breaks, counts on the screen. That is the proof.

## The build, in order; stop at the first that is not done and keep it

| When | What | Done when |
|---|---|---|
| Fri 21:30 to 23:00 | Studio and Anomalib installed; arm clamped and calibrated with the leader through their tools; RealSense on the mount, fixed | the arm moves from the leader; one RealSense frame saved with depth |
| Fri 23:00 to 01:00 | 40 pictures of good bricks from the fixed view, 10 defective held out; PatchCore trained, exported to OpenVINO, threshold set on the held-out 10; the brick bank: 30 confirmed crops with the bank tool, floors by leave-one-out | Anomalib label and score per brick on the NPU; the bank judge gives confirm on good, flip on the torch brick |
| Sat 08:00 to 11:00 | 20 picks shown by hand in four rows; the mover's fit; the pick gate: depth blob, track, last look; HELD by jaw position | the first judged pick, then ten in a row |
| Sat 11:00 to 14:00 | 12 drops shown into the bowls; the place gate; the outcome; the ledger and the screen with latency per step | a full cycle with the judge, rows on the screen |
| Sat 14:00 to 19:00 | the breaks one by one; the two recorded rounds; film it | the counts of round 1 and 2 |
| Sat evening | NPU for the embedder and Anomalib, latency numbers; the where YOLO on Modal if the second person can; the wrist last look | |
| Sun morning | rehearse; freeze the numbers; the pitch | |

Keep order if time runs out: the pick gate with its outcome; the place gate; the breaks; the card.

## What the second person does on arrival

The arm side: LeRobot calibration, the shown picks and drops, the runtime's action source and callback, the
latency measurement. Jagan keeps the judge, bank, gates, breaks and the pitch. Bujji and Akhil remote: the
where YOLO on Modal from the Saturday pictures, and scripts.

## Lines for the judges

Every team here built a robot that sorts. We built what happens when it is wrong. Before the gripper closes a
judge checks the claim with evidence Anomalib never used. After each move the world answers. Only then the
row says placed. Same arm, two rounds, the counts are on the screen. Our company does this on battery lines
today; the printed sheets show that cell.

## Intel's own guide (ERH2026.md in the physical-ai-studio repo, branch erh2026; copy beside this file)

What it fixes for the build, beyond the slides:
- Objects: "tabletop objects (such as Duplo bricks)"; rules at kickoff. Three cameras: overhead, wrist, a second
  external one. Overhead = our CHECK camera.
- Laptop: Ubuntu 26.04; Intel drivers from the Edge Pack guide; Studio native: backend `uv run --extra xpu
  physicalai-studio serve` on :7860, UI `npm run start` on :3000; or Docker.
- Modal: 100 USD credit each; `uvx --python 3.13 --from 'modal[api-proxy-support]>=1.6.3,<2' modal setup`
  as the backend user; Settings, Training Targets, Modal Provider. Set it up early (image build takes minutes).
- Anomalib in its own venv: `uv venv anomalib-env && source anomalib-env/bin/activate && uv pip install
  "anomalib[openvino,xpu]"`. PatchCore trains in 3 to 5 minutes on the laptop's XPU; PaDiM in 1 minute. Models
  export to OpenVINO; the OpenVINO inferencer runs them. Train on good images only.
- Studio records teleop episodes and trains ACT, SmolVLA, Pi0.5 on Modal; exports OpenVINO/ONNX; "Run model".
- Close the loop "how you connect them is up to you": OpenVINO PhysicalAI `InferenceModel(...)` runs exported
  policies outside the UI. Build a way to stop the arm safely.
- Optimise: decide which model runs where and **measure** latency per step and per sorting cycle, power,
  temperature. "Judges want evidence, not claims."

Our reading: the REASON box is ours (the mover and the judge); a policy is optional and judged, never the
judge. Anomalib is the WHAT claim. The second external camera is not needed; the wrist camera is the last look.

