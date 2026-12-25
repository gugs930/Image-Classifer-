import io, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

HERE = Path(__file__).parent
if not (HERE / "model.keras").exists():
    raise SystemExit("No model found. Run train.py first.")
model = tf.keras.models.load_model(HERE / "model.keras")
labels = json.loads((HERE / "labels.json").read_text())

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_methods=["*"], allow_headers=["*"])

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(file.file.read()))).convert("RGB").resize((224, 224))
    except Exception:
        raise HTTPException(400, "That file is not a readable image.")
    probs = model.predict(np.array(img, dtype=np.float32)[None], verbose=0)[0]
    top = probs.argsort()[::-1][:3]
    return {"sure": bool(probs[top[0]] >= 0.7),
            "results": [{"label": labels[i], "confidence": float(probs[i])} for i in top]}
