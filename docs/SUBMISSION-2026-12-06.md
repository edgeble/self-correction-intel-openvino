---
title: "A pick-and-place cell that never acts on an unverified claim"
subtitle: "Intel Physical AI Challenge, ERH 2026, Zurich, 4 to 6 December 2026"
author: "Team Edgeble  ·  github.com/edgeble/self-correction-intel-openvino"
date: "6 December 2026"
---

## 1. The problem we chose

A robot sees a brick, a model says "good", and the arm moves. In every deployment we have run, the model is right most of the time and wrong at the worst time: a mark turned away from the camera, a hand still in the picture, an object that is not a brick at all. The model never knows which of its answers is the wrong one.

Our entry puts a governing layer between the model and the motor. Every model output is a **claim**. Before the arm commits, independent **witnesses** that do not share the model's weights look at the same moment: the depth camera, the gripper, a bank of confirmed examples, the colour under the jaws. A fixed rule turns the witnesses into a **verdict**: CONFIRMED, FLIP, HOLD, ABSTAIN or NOVEL. Every claim, witness and verdict is one row in a **ledger**, with the milliseconds it cost. The arm acts only on a verdict. It never acts on a claim.

The sorting itself is simple on purpose. The point of the entry is what happens when the simple thing is wrong, and the proof is the ledger from the night before submission, which we include unedited.

## 2. The cell

| Part | What it is |
|---|---|
| Arm | SO-101 follower on Feetech STS3215 servos, 5 V supply, driven through the PhysicalAI runtime (`RobotRuntime`, `physicalai_so101_plugin`), calibrated in Physical AI Studio |
| Check camera | Intel RealSense D415 above the pick zone, colour 640×480 with depth aligned to colour |
| Objects | Duplo bricks from the kit: good bricks, one "defect" brick marked with an X, a plastic cup as the thing that is not a brick |
| Plates | green = ACCEPT, pink = REJECT, blue = REVIEW (a person decides) |
| Pick zone | a taped square with four taught spots |
| Compute | Intel Core Ultra laptop from the station, CPU inference through OpenVINO. NPU and iGPU userspace drivers were not installed on the station image, so all numbers below are CPU numbers. |

![The cell as the check camera sees it: three plates, the taped pick zone with the four taught spots, the SO-101 at rest.](figures/cell-from-above.jpg)

One cycle: the camera waits until the arm is parked and nothing moves for three seconds, finds the raised object by depth, crops it, and the eye makes its claim. The judge checks the claim. If the verdict allows it, the arm goes above the spot, descends, closes, lifts, carries, and opens over the plate the verdict named. Two gates sit in that path, one before the jaws close and one before they open, and a third check reads the gripper after the lift.

## 3. The Intel stack, as used

- **Anomalib 2.8, PatchCore** with a `wide_resnet50_2` backbone, trained on 32 good brick crops, tested on good and defect crops (AUROC 1.0 on our small test set), exported with `Engine.export(ExportType.OPENVINO)` and run with `OpenVINOInferencer`. This is the eye: it makes the WHAT claim, good or defect, from the anomaly score.
- **OpenVINO runtime** for both models on the cell: the PatchCore IR and a frozen ResNet50-v2 embedder (224 to 2048, fp16 IR) that the judge uses to compare the crop against the bank of confirmed crops.
- **PhysicalAI runtime** for the arm: our mover is an `ActionSource`; the runtime calls it at 30 Hz with the robot state and the camera frames, and the mover returns the next joint target. Gates run inside that callback.
- **Physical AI Studio** for the SO-101 calibration, which we read back from the servo EEPROM into `data/follower.json`, and for the servo and camera checks during bring-up.

![Physical AI Studio on the station: the SO-101 follower connected and calibrated.](figures/studio-robot.jpg)

![Physical AI Studio: the camera page with the cell in view.](figures/studio-camera.jpg)

We did not train a VLA policy. The schedule did not allow a policy that could be trusted on stage, and a policy would have hidden exactly the thing we wanted to show: the moment a model is wrong and something else catches it.

## 4. The judge

A claim is one sentence with a thing, a place and a label: "brick at (346, 304) is good". Witnesses vote FOR, AGAINST or UNSURE, and an AGAINST vote may name what it thinks is true instead.

| Gate | Claim | Witnesses | Verdict rule |
|---|---|---|---|
| SEE | the crop is good / defect (Anomalib) | bank: nearest confirmed crops by cosine distance, with floors; gap between the two nearest classes | within the confirm floor and agreeing → CONFIRMED; nearest class differs and is inside the flip floor → FLIP; two classes equally near → ABSTAIN (blue plate); beyond the novel floor → NOVEL |
| SEE, physical | the thing is a brick | depth: height of the raised blob above the table plane | outside 15 to 40 mm → NOVEL "not a brick", refused before the eye votes |
| FIND | the brick is on a taught spot | nearest taught spot in pixels | farther than 25 px → refused, "put the brick on a dot"; the cell does not guess a pose |
| CLOSE | something stands at the claimed place | depth at the place; the blob is still where the claim said | flat at the place but a blob elsewhere → FLIP to the new place; flat and nothing → NOVEL; else CONFIRMED |
| LIFT | the brick is held | gripper position after closing: 5.7 on air, about 23 on a brick | more than 8 from the air value → held; else not held, go back for a second try, then give up |
| OPEN | the right plate is under the jaws | depth rim around the plate pixel; colour under the jaws against the three plate colours learned at start | colour of another plate → FLIP to where that colour is now; a tall thing → NOVEL "a cup, not a plate"; depth holes under the gripper do not vote |

Two independent AGAINST votes naming the same other answer flip the claim. One AGAINST holds. "Nothing is there" refuses. The rule is the same at every gate; only the witnesses change.

Every verdict is a ledger row: `id, time, brick, step, claim, verdict, label, distance, margin, ms, witnesses, outcome, note`. The ledger is a CSV and a JSONL, written as the cell runs, never rewritten.

## 5. Design decisions and why

1. **Taught spots instead of a WHERE model.** Four pick poses taught with the motors on, each tied to the pixel the camera read with the arm parked. A brick farther than 25 px from a taught spot is refused, not estimated. On a two-day build a wrong pose estimate looks like a working demo until it drags a brick off the table; a refusal is visible, honest, and a ledger row.
2. **Teach with the motors on, in reverse.** We first taught twenty picks by hand with torque off. On replay the arm settled 1 to 3 cm from the taught place every time: the servos sag under their own weight when they hold a pose, and the gripper plane turns a little. A Duplo brick is 31 mm wide. We threw those twenty away, drove the arm to a grip pose under power, placed the brick between the jaws, closed, read the gripper, lifted, and only then saved the pose and the pixel. Four spots, all four grip first time.
3. **Jaws open to 65, not 100.** At 100 the moving jaw stands almost horizontal and sweeps down over the brick from above; at the taught 65 it sweeps at brick height and closes on the brick's side.
4. **A physical witness before the eye.** After the cup was judged "good" (section 7) we added the cheapest witness we have: the object's height from the depth camera. A brick is 25 mm. Anything else is refused before the eye's opinion matters.
5. **The place gate trusts colour, not depth, under the gripper.** With the gripper over the plate the depth image has holes, and the first run held seven times before placing. Now depth does not vote there; the plate colour under the jaws does, and it also says where the plate went if someone moved it.
6. **Wait for the hand.** Two picks were lost because the camera looked while a hand was still on the brick. The cell now waits three seconds of stillness after parking before it looks.

## 6. Measured on the night (run `20261206-0006-judge-on`, 00:06 to 00:30 local, judge on)

| Measure | Value |
|---|---|
| Ledger rows | 366 |
| Looks (SEE rows) | 162 |
| SEE verdicts | CONFIRMED 89, FLIP 40, ABSTAIN 33 |
| Eye claim → final label | defect→defect 75, good→good 47, defect→good (flipped) 40 |
| Time per look, eye + judge, median (min, max) | 133 ms (118, 174) on CPU |
| of which Anomalib PatchCore via OpenVINO, median | 122 ms |
| of which judge, embed + bank + rule, median | 10 ms |
| Place gate OPEN, per check | 5 to 23 ms |
| Refused for being off a taught spot | 134 looks |
| Grips attempted | 47: held 23, not held 24 |
| Bricks placed | 23: green 16, pink 6, blue 1 |
| Gave up after three missed grips | 5 bricks |
| Bank distance of every look | 0.38 to 0.77 (floors: confirm 0.9, flip 0.6, novel 1.2) |

The 134 refusals are mostly the same brick looked at every three seconds until it was moved onto a spot: the cell says why and waits. The 24 missed grips come from three causes we could read off the crops and the gripper values: a hand still in the picture, a brick placed just past the 25 px tolerance, and the brick on its side. Every miss is a row with the gripper value.

A short second run after the height witness was added (`20261206-0031-judge-on`, 8 looks): CONFIRMED 5, ABSTAIN 1 placed on blue, NOVEL "not a brick" 2, refused without a move.

## 7. Where it was wrong, and what we did

- **The cup was accepted.** Placed on a spot, the cup was cropped, Anomalib scored it 0.35 (good), and its bank distance was 0.45, closer to the good bricks than most real bricks. The judge confirmed "good", the gripper closed on the cup, read 28.8 (held), and the arm put the cup on the green plate. The eye and the bank share the same kind of evidence, texture, and both were fooled. Fix: the depth height witness in section 5, which refuses before either votes. We claim it fired twice in the last run; we have not yet had the cup in front of it with a clear crop, so we do not claim the cup is solved.
- **One defect brick went to green.** Of four placements of the X-marked brick, three went to pink and one to green: the brick was turned so the X faced away from the camera. The eye saw a plain brick and the bank agreed. A single camera above cannot see a mark on the far side. Fix on the day: present the mark to the camera; the honest fix is a second view or a turn before the look.
- **The judge is not steady on the defect.** On six consecutive looks at the same defect brick it said defect five times, flipped once and abstained once, with scores a few hundredths from the floor. The defect bank is thin: ten crops of one brick. We prefer an abstain to a confident wrong answer, so the blue plate exists.
- **Two misses with a hand in the crop**, fixed by the three-second wait.
- **The arm pressed into the plate** on the first run, because the plate poses were also hand-taught with torque off. Raised by eight units of shoulder lift.

## 7b. The same brick, three verdicts

The X-marked brick placed at three of the taught spots, judge on, from the live screen take (`docs/video/edgeble-erh2026-studio-live-run.mp4`, 1:23) and the ledgers: at spot 1 the X faces the camera, defect CONFIRMED, pink plate. At spot 4 the X is half seen; the eye says defect, but the crop sits between the two bank classes, ABSTAIN, blue REVIEW plate, a person decides. At spot 5, nearest the arm, the viewing angle hides most of the X; the eye still says defect, just over its threshold, but the bank's nearest examples are good bricks and the rule flipped the claim to good: green plate, wrong. Here the eye was right and the judge overruled it. The reason is in the row: the two AGAINST votes that flipped it, the bank's nearest class and the gap between classes, come from the same embedding and are not independent; the rule counted one witness twice. The fix is known and small: the gap is a margin, not a witness, and a flip needs a witness of another kind, a second view or the eye's own heat map. The ledger is what made this visible. The README of the repository opens with this moment.

## 8. What the judge-off run shows (run `20261206-1129-judge-off`, 11:30 to 11:41)

The same cell with `--judge off` runs the eye and the arm without the gates. In 31 looks the eye alone called the cup "good" twice and the 9 V battery "good" once, and the arm carried all three to a plate, the cup once to green and once to pink. Five grips closed on air and the arm carried nothing to the plate, because without the HELD check the cell does not know. The same morning with the judge on (run `20261206-1053-judge-on`, 73 looks): the cup and the capped brick were refused as "not a brick" by the depth witness every time they were placed, a missed grip was retried and the second grip held, and 10 bricks were placed, 8 green, 2 pink. One wrong placement remains on the judge-on side: the 9 V battery, 17 mm tall, passed the height witness, the eye said defect, the bank flipped it to good, and it went to green. The bank has never seen a battery; this is the FLIP rule doing exactly what it was told with evidence that was not enough. The cell's own camera recording of both runs, with the verdict line on the picture, is in the repository under `docs/video/`.

## 9. Efficiency

Everything runs on the laptop CPU through OpenVINO: 133 ms per look, 10 ms of which is the judge. The arm moves at taught speed with 1.2 s per segment and 0.4 s settle; one full cycle is about 12 s, most of it motion. The judge adds nothing a person would notice. NPU and iGPU were not used because the drivers were not on the station image; the IR models are the same files and would move there without change.

## 10. Repository

`github.com/edgeble/self-correction-intel-openvino`, public for the review. It holds the code, the taught spots, the brick bank, the frozen public ResNet50 embedder as OpenVINO IR, the trained PatchCore IR, and the night's ledgers with crops. No customer data. `cell/` holds the runner, the mover, the gates, the depth finder, the teaching tool and the Anomalib training; `judge/` holds the embedder, the bank, the verdict rule and the ledger; `data/` the calibration and the taught spots; `runs/` the ledgers and crops from the night, copied from the station.

## 11. Backup video, 30 to 60 s, shot list

1. 0 to 8 s. Camera view with the four spots. A good brick goes on spot 1. Caption from the ledger: `SEE good CONFIRMED 0.63 · 128 ms`.
2. 8 to 20 s. The arm descends, closes, lifts. Caption: `LIFT held · gripper 22.8`. Carries to green. Caption: `OPEN bowl accept CONFIRMED · colour:for`.
3. 20 to 30 s. The X brick on spot 3. Caption: `SEE defect CONFIRMED`. To pink.
4. 30 to 40 s. A brick off the spot. Arm stays parked. Caption: `FIND NOVEL · nearest spot 32 px · put the brick on a dot`.
5. 40 to 50 s. The cup on a spot, judge on. Caption: `SEE NOVEL · not a brick · 41 mm`, the arm stays. Beside it, judge off: the cup called good and carried to green.
6. 50 to 60 s. The ledger scrolling on the laptop. Closing line: "The arm never acts on a claim. Only on a verdict."
