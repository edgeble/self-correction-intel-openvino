"""The judge's eye: a frozen ResNet50 on OpenVINO. It makes no claim; it turns a picture into 2048 numbers.

Model: judge/models/resnet50-v2-embedding.xml (fp16 IR, input 1x3x224x224, output 1x2048), the same
embedder the Edgeble correction library uses on the battery line, converted on 3 Dec 2026.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HERE = Path(__file__).resolve().parent


class Embedder:
    def __init__(self, model_xml: str | Path = HERE / "models" / "resnet50-v2-embedding.xml", device: str = "CPU"):
        import openvino as ov

        core = ov.Core()
        self.device = device if device in core.available_devices or device == "AUTO" else "CPU"
        self.model = core.compile_model(str(model_xml), self.device)
        self.out = self.model.output(0)

    @staticmethod
    def preprocess(crop_bgr: np.ndarray, margin: float = 0.0) -> np.ndarray:
        if margin > 0:
            h, w = crop_bgr.shape[:2]
            my, mx = int(h * margin / 2), int(w * margin / 2)
            crop_bgr = cv2.copyMakeBorder(crop_bgr, my, my, mx, mx, cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        return x.transpose(2, 0, 1)[None]

    def __call__(self, crop_bgr: np.ndarray) -> np.ndarray:
        e = self.model(self.preprocess(crop_bgr))[self.out][0].astype(np.float32)
        n = np.linalg.norm(e)
        return e / n if n > 0 else e
