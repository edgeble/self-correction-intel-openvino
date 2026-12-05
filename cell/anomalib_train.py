#!/usr/bin/env python3
"""Train PatchCore on the good brick crops, test on the held-out ones, export to OpenVINO.

    source ~/erh/anomalib-env/bin/activate
    python cell/anomalib_train.py --data data/bricks --out models/anomalib

Reads the layout capture.py writes (train/good, test/good, test/defect). Writes
models/anomalib/<...>/model.xml + model.bin + metadata.json, the files the judge's
AnomalyClaim (cell/anomaly.py) loads with Anomalib's OpenVINOInferencer.

API as in Anomalib 2.8 (read from its source on 4 Dec): Folder datamodule, Patchcore,
Engine.fit / Engine.test / Engine.export(ExportType.OPENVINO).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bricks")
    ap.add_argument("--out", default="models/anomalib")
    ap.add_argument("--model", default="Patchcore", choices=["Patchcore", "Padim"])
    ap.add_argument("--backbone", default="wide_resnet50_2")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--coreset", type=float, default=0.1)
    ap.add_argument("--accelerator", default="auto", help="auto, cpu, xpu")
    a = ap.parse_args()

    from anomalib.data import Folder
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Padim, Patchcore

    root = Path(a.data)
    dm = Folder(
        name="bricks",
        root=root,
        normal_dir="train/good",
        abnormal_dir="test/defect",
        normal_test_dir="test/good",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=2,
        seed=0,
    )
    if a.model == "Patchcore":
        model = Patchcore(backbone=a.backbone, layers=("layer2", "layer3"), pre_trained=True,
                          coreset_sampling_ratio=a.coreset, num_neighbors=9)
    else:
        model = Padim(backbone="resnet18", layers=("layer1", "layer2", "layer3"), pre_trained=True)

    engine = Engine(default_root_dir=a.out, accelerator=a.accelerator, max_epochs=1)
    engine.fit(model=model, datamodule=dm)
    results = engine.test(model=model, datamodule=dm)
    print("test:", results)
    exported = engine.export(model=model, export_type=ExportType.OPENVINO, export_root=a.out)
    print("exported:", exported)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
