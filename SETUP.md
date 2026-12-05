# Setup, step by step, for someone new to the SO-101

Everything here was read from Intel's guide and docs on 4 December, or done on the station laptop that night.
Where a step was not yet run by us it says so. Work top to bottom; do not skip the checks.

## 0. What is on the table and what each thing is

| Thing | What it is | Connects to |
|---|---|---|
| SO-101 follower, black | the arm that works; six Feetech bus servos, one control board with a USB-C socket and a 12 V barrel socket | USB hub; its own power supply (the Leicke bag) |
| SO-101 leader, white | the same arm with handles and no gripper load; you move it by hand and the follower copies it | USB hub; its own power supply |
| Wrist camera | a small USB colour camera screwed to the follower's gripper | USB hub |
| RealSense D415, two of them | colour plus depth camera; one is our CHECK camera above the table | USB 3 port on the hub or the laptop |
| QHD webcam | a plain USB camera; spare | not needed |
| USB hub | powered hub; everything above goes through it | the laptop's USB-C |
| Desk mounts, clamps | arm-style mounts to hold a camera over the table; quick clamps for the arm base | table edge |
| Plates, pink, green, blue | the bins: pink REJECT, blue REVIEW, green or the box ACCEPT | table |
| Duplo bricks | the objects; some marked with an X are the defective ones | pick zone |
| Laptop | HP OmniBook Ultra, Core Ultra X9 388H, Ubuntu 26.04, NPU and iGPU present | |

Order of plugging, power off first: hub into the laptop; follower USB and power; leader USB and power; wrist
camera; RealSense. Then power on. Keep both arms' cables free of the arm's own sweep.

## 1. The laptop, what is done and what is pending (4 Dec, 22:00 to 23:00)

Done over ssh from Jagan's laptop: git, curl, build tools, Node 22, npm 9, uv 0.13; Physical AI Studio cloned,
branch `erh2026`, at `~/erh/physical-ai-studio`; logs in `~/erh/logs/`. Running in the background:
`uv sync --extra xpu` for the Studio backend, then the Anomalib venv at `~/erh/anomalib-env`, and `npm install`
for the UI. Check them:

```bash
tail -3 ~/erh/logs/py-chain.log      # ends with SYNC_OK then ANOMALIB_OK
tail -3 ~/erh/logs/ui-npm3.log       # ends with NPM_OK
```

Pending and to be confirmed with an Intel engineer: the Intel userspace drivers (level-zero, OpenCL, the NPU
driver). The kernel devices exist (`/dev/accel/accel0`, `/dev/dri/renderD128`) but no `libze_*` or
`intel-opencl-icd` package was found. Intel's guide points to the Edge Pack installer; the PhysicalAI docs say
for the GPU: `sudo apt install ocl-icd-libopencl1 intel-opencl-icd`, then `sudo usermod -aG render $USER`,
log out and in, and `clinfo -l` must list the GPU. Ask the engineer for the NPU package before installing anything.

Start Studio, two terminals on the laptop:

```bash
# terminal 1, backend on http://localhost:7860
cd ~/erh/physical-ai-studio/application/backend && uv run --extra xpu physicalai-studio serve
# terminal 2, UI on http://localhost:3000
cd ~/erh/physical-ai-studio/application/ui && npm run start
```

Open http://localhost:3000. If the browser shows nothing, the backend terminal says why.

## 2. Find the arms' ports

```bash
ls /dev/ttyACM* /dev/ttyUSB*         # with both arms plugged: two devices
sudo usermod -aG dialout $USER       # once; then log out and in
```

To know which is which: unplug the leader, run `ls` again, the one that vanished is the leader. Write both
down; they can swap after a reboot, so prefer `/dev/serial/by-id/...` names when a config asks for a port.

## 3. Calibrate both arms, in Studio

Studio, Robots, Add robot, SO101 Follower. The wizard:

1. **Motor setup.** Only if the control board was never configured; the station arms are "assembled", so most
   likely skip. If asked, it sets each servo's ID one by one with one motor plugged at a time, as the wizard says.
2. **Calibration.** The wizard asks you to move every joint through its full range by hand, slowly, to both
   ends, including the gripper open and closed. Do it twice. This records each joint's range on the board.
3. **Verification.** Move the arm; the drawing on the screen must follow. If a joint moves the wrong way,
   calibrate again.

Repeat for the leader as SO101 Leader. Then Environments, New: pick the follower and the leader, add the cameras
(next section), save. Open the environment: the follower must copy the leader when you move it. Hold the
leader firmly the first time; the follower jumps to the leader's pose at start.

Safety: keep a hand near the follower's power switch at every first run. The runtime docs say to build in a
way to stop the arm; for us the stop is pulling the follower's power, and `q` in our program.

## 4. Cameras

Studio, Cameras, Add camera. Add three, verify the preview before saving each:

- `check`: the RealSense, 640x480 at 30 fps for Studio. Our own program opens it again with depth.
- `wrist`: the gripper camera, 640x480 at 30 fps.
- the leader side camera is not needed.

Mount the RealSense on a desk mount, straight down, 50 to 60 cm above the table, so one picture holds the pick
zone, the three plates and nothing else that moves. Fix it, then do not touch it. Every picture for Anomalib,
the bank and the where model comes from this one view.

## 5. Anomalib: the defect detector

In the Anomalib venv:

```bash
source ~/erh/anomalib-env/bin/activate
python -c "import anomalib, openvino; print(anomalib.__version__, openvino.__version__)"
```

Data: 40 pictures of good bricks and 10 of defective ones from the CHECK camera, one brick per picture in
the pick zone, cropped to the brick (our capture script does the crop from the depth blob). Folder layout
Anomalib expects:

```
data/bricks/train/good/*.png        the 40 good ones
data/bricks/test/good/*.png         5 good held out
data/bricks/test/defect/*.png       the 10 defective
```

Train PatchCore (3 to 5 minutes on the laptop's GPU per Intel's guide; CPU also works), export to OpenVINO:

```bash
anomalib train --model Patchcore --data anomalib.data.Folder --data.name bricks --data.root data/bricks \
  --data.normal_dir train/good --data.abnormal_dir test/defect --data.normal_test_dir test/good
anomalib export --model Patchcore --ckpt_path <the checkpoint it printed> --export_type openvino
```

The exact flags may differ in Anomalib 2.8; `anomalib train --help` and the Folder datamodule docs decide. The
result is an OpenVINO model and a threshold; the OpenVINO inferencer gives a score and a heat map per crop.
That score with the label is the WHAT claim our judge checks.

## 6. Our program on the runtime, where the judge sits

The PhysicalAI runtime runs a loop: read the robot and cameras, ask the action source for an action, pass it
through the callbacks, send it. Our two pieces plug into exactly those two seams:

- **The mover is an `ActionSource`:** three methods, `connect`, `update(robot_state, camera_frames, step)`
  which returns the next joint target, `disconnect`. It replays the picks we showed by hand.
- **The gate is a callback:** `on_action_ready(action, step)` may change or hold the action before it is sent;
  `on_action_sent(action, step)` writes the ledger row.

```python
from physicalai.runtime import RobotRuntime
from physicalai_so101_plugin import SO101
from physicalai.capture import UVCCamera

runtime = RobotRuntime(
    fps=30,
    robot=SO101(port="/dev/ttyACM1", calibration="follower.json"),
    action_source=Mover(...),            # cell/mover.py
    cameras={"wrist": UVCCamera(device="/dev/video2", width=640, height=480)},
    callbacks=[Gate(...), Ledger(...)],  # cell/gate.py, judge/ledger.py
)
with runtime:
    runtime.run()
```

Our scripts, in this order, each with its command in TODO.md: `cell/calib_from_board.py` turns the wizard's
calibration into the JSON the plugin loads; `cell/teach.py` shows picks with torque off (move the gripper onto
the brick by hand, press a key, the joints and the brick's pixel are saved); `cell/run.py` is the cell with
the judge on or off. `~/erh/scan-loop.sh` on the laptop shows live which servos answer.

## 7. The judge, what it needs from the laptop

The judge is plain Python on OpenVINO: a frozen ResNet50 embedder (IR in `judge/`), a bank of confirmed crops,
cosine distance, four floors. It needs the Anomalib score and crop for WHAT, the depth frame and the brick's
place for WHERE, and the jaw position and the before/after pictures for the outcome. All of that exists once
sections 3 to 6 are done. See docs/PLAN.md for the claims and witnesses table.

## 8. Modal, only for a policy or the where model

Intel's guide: 100 USD credit each; `uvx --python 3.13 --from 'modal[api-proxy-support]>=1.6.3,<2' modal
setup` as the user who runs the backend; then Studio, Settings, Training Targets, Modal Provider, Deploy and
connect. Set up early if the where model or a shadow policy is going to be trained; not needed for Anomalib.
