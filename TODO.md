# TODO, by owner. Tick in place; one line per item; newest state at the top of the line.

Owners: J = Jagan (on site), S = second builder (on site from Sat afternoon; remote before), B = Bujji, A = Akhil.

## Friday night, J
- [ ] Station laptop: Intel drivers checked (NPU `/dev/accel/accel0` and iGPU present; level-zero/OpenCL userspace to confirm)
- [ ] Studio backend synced (`uv sync --extra xpu`) and serving on :7860; UI `npm install` and :3000
- [ ] Anomalib venv (`anomalib[openvino,xpu]`) installed
- [ ] Arms on the hub, both powered; ports found; follower and leader calibrated in Studio's SO101 wizard
- [ ] RealSense on the desk mount, straight down, 50 to 60 cm, view holds pick zone + three bowls + nothing else moves after this
- [ ] 40 pictures of good bricks + 10 defective from the fixed view (`cell/capture.py`), saved under `data/bricks/`
- [ ] PatchCore trained on the good ones, exported to OpenVINO, threshold set on the 10 held out
- [ ] Brick bank: 30 confirmed crops with the bank tool; floors by leave-one-out

## Saturday morning, J (S remote: review episodes, read the runtime docs)
- [ ] 20 picks shown by hand with the leader, four rows over the pick zone; angles saved per pick
- [ ] Mover: place seen -> arm angles from the shown picks
- [ ] Pick gate: depth blob, track, last look; HELD by jaw position; first judged pick, then ten in a row

## Saturday afternoon, J + S
- [ ] 12 drops shown into the bowls; place gate; outcome (bowl gained one)
- [ ] Ledger + screen: rows, counts, latency per step
- [ ] Breaks one by one: torch, lamp off, unknown object, push, swap bowls, cup/hand
- [ ] Two recorded rounds, judge off / judge on, same bricks, same breaks; film it

## Saturday evening, S
- [ ] Anomalib and embedder on the NPU; latency, power, temperature measured the way the rubric asks
- [ ] Wrist camera as the last-look witness (optional)
- [ ] ACT policy from the shown episodes on Modal, in shadow only (optional)

## Remote, B and A
- [ ] B: where-model YOLO on the Saturday brick pictures, trained on Modal, exported to OpenVINO (replaces the depth blob)
- [ ] A: the answer key sheet and the break script printed; help with the pitch wording

## Sunday morning, all
- [ ] Rehearse; freeze the counts; the card; the ledger file for the judges

Keep order if time runs out: pick gate with its outcome; place gate; breaks; card.
