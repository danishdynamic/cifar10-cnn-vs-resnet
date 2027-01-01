from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.predict import Predictor

app = FastAPI()
models = {name: Predictor(name) for name in ("custom_cnn", "resnet18")}


@app.post("/predict")
def predict(file: UploadFile = File(...),
            model: Literal["custom_cnn", "resnet18"] = "resnet18"):
    try:
        image = Image.open(file.file)
        return {"predictions": models[model].predict(image)}
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Not a valid image")