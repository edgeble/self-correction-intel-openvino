# TODO, by owner. Tick in place; one line per item; newest state at the top of the line.

Owners: J = Jagan (on site), S = second builder (on site from Sat afternoon; remote before), B = Bujji, A = Akhil.

All commands run on the station laptop from the Studio backend folder, whose venv has the runtime, the
SO-101 plugin, pyrealsense2, OpenCV and OpenVINO. `R` is this repository's path.

```
cd ~/erh && git clone git@github.com:openedev/edgeble-erh2026.git     # once; then git pull
R=~/erh/edgeble-erh2026
cd ~/erh/physical-ai-studio/application/backend
P=".venv/bin/python"; export PYTHONPATH=$R
```

## Saturday 08:00, J: the arm answers (done 4 Dec night: laptop, Studio, Anomalib venv, device rules, repo)
- [ ] `bash ~/erh/scan-loop.sh`; push every plug on the white arm from base to gripper until servos 1..6 answer
- [ ] Studio (http://localhost:3000): Robots, Add robot, SO101 Follower, the port that answers; calibration wizard, every joint to both ends twice, gripper open and closed; verification
- [ ] `$P $R/cell/calib_from_board.py --port /dev/ttyACM0 --out $R/data/follower.json`   (reads what the wizard wrote into the servos)
- [ ] RealSense on the desk mount, straight down, 50 to 60 cm; one view of pick zone + three plates; fixed, never touched again
- [ ] Black arm (leader): plug its chain the same way; only needed for recording episodes; can wait for S

## Saturday 09:00, J: pictures, Anomalib, bank
- [ ] `cd $R && $P -m cell.capture --out data/bricks --label good` (40 shots, SPACE each), then `--label good --test` (5), then `--label defect` (10)
- [ ] `source ~/erh/anomalib-env/bin/activate && cd $R && python -m cell.anomalib_train --data data/bricks --out models/anomalib`; note the exported model.xml path
- [ ] `cd $R && $P -m judge.bank build --crops data/bricks/train/good:good data/bricks/test/defect:defect --out judge/banks/bricks` (prints the floors; 20 ms a verdict on CPU, measured 5 Dec)
- [ ] Check: a torch-lit good brick through `cell.anomaly` says defect, the bank flips it back

## Saturday 10:30, J: show the picks, first judged pick
- [ ] `cd $R && $P -m cell.teach --port /dev/ttyACM0 --calibration data/follower.json --out data/taught.json`: 20 picks (a, p, c) in four rows, e once on air, r once, bowls 1 2 3
- [ ] `cd $R && $P -m cell.run --port /dev/ttyACM0 --calibration data/follower.json --taught data/taught.json --anomalib models/anomalib/<...>/model.xml --bank judge/banks/bricks --judge on --run runs/first`
- [ ] Ten picks in a row with HELD confirmed in the ledger; then `--judge off` once for the comparison

## Saturday afternoon, J + S
- [ ] Place gate: the bowl's pixel from the taught bowl pose (gate.py TODO) and the before/after count (PLACED)
- [ ] Breaks one by one: torch, lamp off, unknown object, push, swap bowls, cup or hand
- [ ] Two recorded rounds, judge off / judge on, same bricks, same breaks; film it; `runs/round1`, `runs/round2`
- [ ] The screen: counts and latency per step already drawn on the cell window; a cleaner page if time

## Saturday evening, S
- [ ] Embedder on NPU (`--device NPU`), Anomalib on NPU; latency, power, temperature measured for the rubric
- [ ] Wrist camera as the last-look witness at CLOSE (optional)
- [ ] ACT from the shown episodes on Modal, in shadow only (optional)

## Remote, B and A
- [ ] B: where-model YOLO on `data/bricks/frames/*_color.png` (the blob boxes are in the _meta.json), trained on Modal, exported to OpenVINO; replaces the depth blob in cell/depth.py
- [ ] A: the answer key sheet and the break script printed; pitch wording

## Sunday morning, all
- [ ] Rehearse; freeze the counts; the card; the ledger files for the judges

Keep order if time runs out: pick gate with its outcome; place gate; breaks; card.
