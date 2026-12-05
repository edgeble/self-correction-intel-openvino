# Edgeble at ERH 2026, Zurich: a sorting cell that corrects itself

Intel Physical AI Challenge, 4 to 6 December 2026, J Floor Zurich. Team: Jagan Teki (on site), a second builder
from Saturday afternoon, Bujji and Akhil remote.

**In one sentence.** Every team here builds a robot that sorts bricks. We build what happens when it is wrong:
before the gripper closes, a judge checks the claim with evidence the model never used; after each move the
world answers; only then the row says "placed". Same arm, two rounds, judge off and judge on, counts on the screen.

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

## The code (written 5 Dec, 01:00 to 07:00; the judge path tested on CPU, the arm path untested until the arm answers)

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
| `cell/teach.py` | show picks by hand with torque off: above, pick, close; closed on air; rest; bowls | Studio venv, screen |
| `cell/mover.py` | the ActionSource: replays shown picks by pixel; the sequence with the two gates in it | Studio venv |
| `cell/gate.py` | the pick gate (depth, track), the place gate (rim), HELD from the jaw's position | Studio venv |
| `cell/run.py` | the cell: see, judge, pick, place, ledger; `--judge on|off` | Studio venv, screen |

Nothing in this repository contains customer data.
