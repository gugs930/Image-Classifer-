import io, json
from pathlib import Path
import tensorflow as tf # pyright: ignore[reportMissingModuleSource]
from fastapi import FastAPI, File, HTTPException, UploadFile # pyright: ignore[reportMissingImports]
from fastapi.middleware.cors import CORSMiddleware # pyright: ignore[reportMissingImports]
from PIL import Image, ImageOps # pyright: ignore[reportMissingImports]

HERE = Path(__file__).parent
if not (HERE / "model.keras").exists():
    raise SystemExit("No model found. Run train.py first.")
model = tf.keras.models.load_model(HERE / "model.keras")
labels = json.loads((HERE / "labels.json").read_text())

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_methods=["*"], allow_headers=["*"])

@app.post("/api/predict")
@app.post("/predict")
def predict(file: UploadFile = File(...)):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(file.file.read()))).convert("RGB").resize((224, 224))
    except Exception:
        raise HTTPException(400, "That file is not a readable image.")
    probs = model.predict(tf.keras.utils.img_to_array(img, dtype="float32")[None], verbose=0)[0]
    top = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:3]
    return {"sure": bool(probs[top[0]] >= 0.7),
            "results": [{"label": labels[i], "confidence": float(probs[i])} for i in top]}