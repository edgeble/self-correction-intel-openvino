# Edgeble at ERH 2026, Zurich: a sorting cell that corrects itself

![The cell running live, seen through Physical AI Studio: a defect brick at spot 4 sent to the blue REVIEW plate at 1:23 of the full take](docs/video/studio-live-run.gif)

**Live take, 2 min, screen recording of the station during the judge-on run**: [edgeble-erh2026-studio-live-run.mp4](docs/video/edgeble-erh2026-studio-live-run.mp4). At 1:23 the defect brick at spot 4 is judged ABSTAIN, two classes equally near, and goes to the blue REVIEW plate for a person to decide.


Intel Physical AI Challenge, 4 to 6 December 2026, J Floor Zurich. Team: Jagan Teki (on site), a second builder
from Saturday afternoon, Bujji and Akhil remote.

**In one sentence.** Every team here builds a robot that sorts bricks. We build what happens when it is wrong:
before the gripper closes, a judge checks the claim with evidence the model never used; after each move the
world answers; only then the row says "placed". Same arm, two rounds, judge off and judge on, counts on the screen.


**Submission, 6 Dec 2026.** [The PDF](docs/edgeble-erh2026-submission.pdf) · [judge-on highlights, 91 s](docs/video/edgeble-erh2026-judge-on-highlights.mp4) · [the cup, judge on against judge off, 30 s](docs/video/edgeble-erh2026-cup-judge-on-vs-off.mp4) · ledgers and crops under `runs/` · Studio screenshots under `docs/figures/`.

| Read this | For |
|---|---|
| [docs/PLAN.md](docs/PLAN.md) | the cell, the claims and witnesses, the breaks, the build order by hour |
| [SETUP.md](SETUP.md) | connections, laptop, Studio, arm calibration, cameras, Anomalib, step by step for a first-timer |
| [TODO.md](TODO.md) | the task list with owners; the second builder starts here |
| [docs/KICKOFF-notes.md](docs/KICKOFF-notes.md) | what Intel said at kickoff and what we asked |
| [docs/ERH2026-intel-guide.md](docs/ERH2026-intel-guide.md) | Intel's own guide, copied from the Studio repo |

The pipeline as the challenge names it, with our part in it:

```
PERCEIVE          DETECT              REASON                         EXECUTE            OPTIMIZE
RealSense above   Anomalib PatchCore  our judge: claim + witnesses   SO-101 through     OpenVINO on
one fixed view    score + heat map    -> verdict; the gates before   the PhysicalAI     NPU / iGPU / CPU
                  (the WHAT claim)    the motor; the outcome after;  runtime: our       latency per step
                                      the ledger                     mover + callback   on the screen
```

## State on 6 Dec, 05:40 (submission day)

The cell runs end to end with the judge on. The night's ledgers are in `runs/` (copied from the station):
`20261206-0006-judge-on` has 366 rows, 162 looks, 23 bricks placed (green 16, pink 6, blue 1), 134 refusals for
a brick off its spot, 133 ms per look on CPU (Anomalib 122, judge 10). The honest failures and what changed are in
[docs/SUBMISSION-2026-12-06.md](docs/SUBMISSION-2026-12-06.md) (PDF: `docs/edgeble-erh2026-submission.pdf`).

**Run the cell** on the station laptop (the repo copy is `~/erh/edgeble-erh2026`):

```
bash ~/erh/run-cell.sh on        # judge on (default); the ledger goes to runs/<stamp>-judge-on/ledger.csv
bash ~/erh/run-cell.sh off       # the same cell without the gates
touch runs/<stamp>-judge-on/STOP # stops a run; crops are in runs/<stamp>/crops, the last view in live.jpg
```

Clear the pick zone before starting. Bricks go on the four taught spots: `~/erh/spots.jpg` shows them as red
circles. The cell looks three seconds after the arm is parked and the picture is still; keep hands out.

**Teaching a spot, motors on (the method that works).** Hand-teaching with torque off replayed 1 to 3 cm off.
Instead, drive the arm from a shell with `cell/arm.py`, in the Studio venv, `PYTHONPATH=. PICK_ROI=210,220,190,195`:

```
python -m cell.arm pose                              # print the joints
python -m cell.arm goto -38 24 -48.5 73.5 40.3 65    # above a spot, jaws open at 65
python -m cell.arm goto -38 54 -48.5 73.5 40.3 65    # fixed jaw on the table, open
#   put the brick between the jaws, against the fixed jaw
python -m cell.arm delta grip -60                    # close: about 23 = held, 5.7 = air
python -m cell.arm delta lift -25                    # lift, check it is held
python -m cell.arm goto -38 54 -48.5 73.5 40.3 24    # down again
python -m cell.arm delta grip +41                    # open, the brick stays
python -m cell.arm goto -38 24 -48.5 73.5 40.3 65    # up
python -m cell.arm goto -23 -100 -18 97 50 60        # park
python -m cell.arm brick                             # the brick's pixel from the camera, arm out of view
```

Append to `data/taught.json` `picks`: `{"px": [x, y], "angle": a, "above": [...], "pick": [...], "closed_gripper": 23,
"mode": "motor-on"}`. Joint order: pan, lift, elbow, wrist, roll, grip. The four spots on file: pan −38 / −23 by
elbow −41.5 / −48.9, lift 50 to 55, wrist 73, roll 40.

## The code (judge path and arm path both run on the station as of 6 Dec)

| File | What it is | Runs where |
|---|---|---|
| `cell/depth.py` | opens the RealSense through the runtime; finds the brick as the raised blob in depth; "flat at (x,y)" | Studio venv |
| `cell/capture.py` | saves brick crops and full frames in Anomalib's folder layout | Studio venv, needs the screen |
| `cell/anomalib_train.py` | PatchCore on the good crops, test on the held-out, export to OpenVINO | anomalib-env |
| `cell/anomaly.py` | the WHAT claim: Anomalib's OpenVINO inferencer on a crop, label + score + heat map | either |
| `judge/embed.py` | the judge's eye: frozen ResNet50 IR (fp16, in `judge/models/`), 2048 numbers per crop | either |
| `judge/bank.py` | build a bank from crop folders; leave-one-out bench proposes the floors | either |
| `judge/verdict.py` | the judge: CONFIRMED, FLIP, HOLD, ABSTAIN, NOVEL on the WHAT claim; the gate rule for witnesses | either |
| `judge/ledger.py` | one row per claim with witnesses, verdict, outcome, ms; CSV and JSONL; counts for the screen | either |
| `cell/calib_from_board.py` | reads the calibration Studio wrote into the servos, saves the JSON the plugin loads | Studio venv |
| `cell/teach.py` | hand teaching with torque off (kept for the record; replays 1 to 3 cm off, superseded by `cell/arm.py`) | Studio venv, screen |
| `cell/arm.py` | drive the arm from a shell: pose, delta, goto, brick pixel, snapshot; the motors-on teaching tool | Studio venv |
| `cell/align.py` | an experiment in aiming by looking from above; off by default | Studio venv |
| `cell/mover.py` | the ActionSource: the nearest taught spot within 25 px, else refuse; the sequence with the two gates and the HELD check | Studio venv |
| `cell/gate.py` | the pick gate (depth, track), the place gate (rim + plate colour, flips to where the plate went), HELD from the jaw's position | Studio venv |
| `cell/run.py` | the cell: wait for stillness, depth height witness, see, judge, find the spot, pick, place, ledger; `--judge on|off --headless` | anomalib-env |

Nothing in this repository contains customer data.
