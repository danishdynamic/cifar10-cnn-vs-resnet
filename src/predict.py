"""Predict one image with ONNX Runtime. This is the core of the future FastAPI endpoint."""
import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

from . import config as C


class Predictor:
    def __init__(self, name):
        meta = json.loads((C.MODEL_DIR / f"{name}.json").read_text())
        self.classes = meta["classes"]
        self.session = ort.InferenceSession(str(C.MODEL_DIR / f"{name}.onnx"),
                                            providers=["CPUExecutionProvider"])

    def predict(self, image: Image.Image, top_k=3):
        image = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        logits = self.session.run(None, {"image": x})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return [{"label": self.classes[i], "probability": float(p[i])}
                for i in p.argsort()[::-1][:top_k]]


if __name__ == "__main__":  # python -m src.predict photo.jpg [model_name]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "resnet18"
    print(Predictor(model_name).predict(Image.open(sys.argv[1])))
