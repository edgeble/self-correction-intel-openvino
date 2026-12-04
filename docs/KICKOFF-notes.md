# Intel kickoff slides (Fri 4 Dec evening) and the questions to ask

From the five slide photos in this folder.

## What the challenge says

- Build an end-to-end Physical AI solution for robotic defect detection and manipulation with **Intel Physical AI
  Studio, Anomalib and OpenVINO**. VLA workflow through Studio; Anomalib for the visual anomaly and defect
  detection; deploy on Core Ultra Series 3 with CPU, GPU and NPU.
- Primary task: acceptable ("perfect") vs anomalous ("defective") objects, then sort or respond "according to the
  rules revealed at kickoff". Closed loop: PERCEIVE, DETECT, REASON, ACT, OPTIMIZE.
- Technical expectations: (1) Anomalib defect output as a structured signal, label, score or localized region,
  for the downstream policy; (2) VLA reasoning and task planning in Studio; (3) SO-101 execution; (4) OpenVINO
  optimisation: conversion, precision, graph, pre/post-processing, device selection; (5) Core Ultra deployment
  across NPU, GPU, CPU; (6) closed-loop demonstration plus a concise explanation of architecture and optimisation.
- Judging, 25 points each: task success (accuracy, cycle time, robustness to shifted objects and clutter);
  Intel tech integration (NPU/iGPU offload, OpenVINO, Robotics AI Suite); system efficiency (latency per
  inference step, thermal headroom, power on Core Ultra); creativity and presentation (original ideas beyond the
  baseline, product presentation).
- Hardware: HP OmniBook Ultra or Dell XPS 16, Core Ultra X9 Series 3 (388H); LeRobot SO-ARM101, leader plus
  follower plus a wrist camera; RealSense D415 and a QHD 2K/60 webcam; desk mounts, USB hub, Legos and bowls.
  Software to install: Physical AI Studio, Anomalib 2.7.0; preinstalled Ubuntu 26.04, NPU and iGPU drivers;
  training on Modal.

## What it changes for us

- **Anomalib is a required piece.** Simplest honest fit: a PatchCore model trained on our confirmed good terminal
  crops (the 70 golden rows), exported to OpenVINO by Anomalib's own exporter, on the NPU. It gives a score and a
  heat map per crop, the "structured signal" they ask for, and the judge takes it as one more witness in the
  model layer, computed differently from YOLO. The cell does not change.
- **Studio is the VLA workflow.** Our mover and gates sit in the runtime's action source and callbacks (design
  section 12). Ask whether a custom action source in plain Python counts.
- **The rubric rewards exactly the breaks:** robustness to shifted objects and clutter is 25 points. Our push,
  swap, cup and photo breaks are that line. Measure latency per step and show it on the screen: 25 more points.
- **There is a wrist camera on their arm.** Our design has none. Leave it unless the pick gate needs it.
- The rules revealed at kickoff decide the objects. Ask before unpacking the batteries.

## Questions, yes or no, for the Intel engineers

1. May we use our own objects, 9 V batteries, with our turntable, camera and lamp, instead of the Legos and
   bowls? Same task: perfect vs defective, sorted by the arm.
2. Anomalib: is it enough that Anomalib gives the anomaly score and map on the terminal crop, with our YOLO
   giving the class, and our judge deciding? Or must the defect decision come from Anomalib alone?
3. Studio: may the action come from our own Python action source on your runtime, with our gate in the
   callback, or must the flow be built inside Studio's interface?
4. Which models may go on the NPU, and how do you want latency, thermal and power measured for the
   efficiency score? Is there a tool you expect us to use?
5. Robotics AI Suite: which part do you expect us to show using? The runtime, the camera plugin, the SO-101 plugin?
6. Can the gripper servo's load or current be read through your driver, or only position?
7. Can Studio's recorder save hand-shown picks as episodes, and how long does a small ACT policy train here on Modal?
8. Demo length, and whether the shifted-objects and clutter test is done live by the judges.

## Answers, Fri 4 Dec about 20:30, and the plan that follows

1 and 2: Legos and Anomalib are required. 3: Studio's role not clear to them either. 4: up to us. 5: fine.
6: not decided. Team: they insist on one or two more people physically at the station; one person is not allowed.

### The Lego variant (design section 16, "our rig is not allowed")

| Step | On the station | What is ours |
|---|---|---|
| PERCEIVE | RealSense above, on the desk mount, one fixed view | the CHECK camera of the design |
| DETECT | Anomalib PatchCore on 30 to 50 pictures of good bricks from that view, exported by Anomalib to OpenVINO, NPU; score and heat map per brick; label by threshold | this is the WHAT claim now |
| REASON | the judge: the claim, the bank of confirmed brick crops (embedder, OpenVINO), depth, the track; verdict confirm, flip, hold, novel; the two gates on the arm; the outcome; the ledger | unchanged |
| ACT | SO-101 through their runtime: the mover from shown picks, the gate as the callback; bowls as bins | unchanged |
| OPTIMIZE | Anomalib, embedder and where model on NPU; latency per step on the screen | unchanged |

- The where model: Friday the raised blob in depth gives the brick's place; Saturday a small YOLO on bricks
  trained on Modal if the pick gate is done.
- The eye-side breaks move to bricks: torch glare (Anomalib says defective, the bank says like a confirmed good one,
  flip), lamp off (hold, backup lamp), a brick never seen (novel). The arm-side breaks are untouched.
- The batteries: the unit runs the battery rig beside the station as our second scene, "the same judge on an
  edge device, on a line that exists". The printed sheets describe that cell; one line at the table joins them.

### Team-up

Two more people on site is the rule, so recruit tonight. The offer to a builder: "the correction layer, the gates
and the ledger are done; join and build the baseline with me; the differentiator is ready." Division:
one on the arm (LeRobot, Studio runtime, shown picks), one on Anomalib and OpenVINO NPU and the latency
numbers, Jagan on the judge, bank, gates, breaks and the pitch; Bujji and Akhil remote on the where model and
scripts. Ask Stefan to announce it, and approach solo builders or pairs first.

### Tonight, in order
1. Install Studio and Anomalib on the station laptop as instructed. Clamp the arm, mount the RealSense, calibrate
   the arm with the leader through their tools.
2. 30 to 50 pictures of good bricks from the RealSense; train PatchCore; export to OpenVINO; a threshold on 10 held-out
   bricks, good and defective.
3. The brick bank: 20 to 40 confirmed crops with the bank tool; floors by leave-one-out.
4. 20 shown picks; the first judged pick with depth as the place.
5. The battery rig on the unit beside, if there is a socket; else Saturday.
