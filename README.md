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

Code lands in `judge/` (bank, verdict, ledger) and `cell/` (mover, gates, runtime wiring). Nothing in this
repository contains customer data.
