"""The WHAT claim: Anomalib's score and label on a brick crop, through its OpenVINO inferencer.

    claim = AnomalyClaim("models/anomalib/weights/openvino/model.xml")
    label, score, heat = claim(crop_bgr)      # label "good" | "defect"

The judge never trusts this alone: it is the claim the bank witness checks.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class AnomalyClaim:
    def __init__(self, model_xml: str | Path, device: str = "AUTO", threshold: float | None = None):
        from anomalib.deploy import OpenVINOInferencer

        self.inferencer = OpenVINOInferencer(path=str(model_xml), device=device)
        self.threshold = threshold      # None: use the threshold Anomalib saved with the model

    def __call__(self, crop_bgr: np.ndarray):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pred = self.inferencer.predict(rgb)
        score = float(np.asarray(pred.pred_score).ravel()[0])
        if self.threshold is None:
            label = "defect" if bool(np.asarray(pred.pred_label).ravel()[0]) else "good"
        else:
            label = "defect" if score >= self.threshold else "good"
        heat = np.asarray(pred.anomaly_map).squeeze() if pred.anomaly_map is not None else None
        return label, score, heat
