import io, json, threading
from pathlib import Path
import numpy as np # pyright: ignore[reportMissingModuleSource]
from fastapi import FastAPI, File, HTTPException, UploadFile # pyright: ignore[reportMissingImports]
from fastapi.middleware.cors import CORSMiddleware # pyright: ignore[reportMissingImports]
from PIL import Image, ImageOps # pyright: ignore[reportMissingImports]

try:
    from ai_edge_litert.interpreter import Interpreter  # used on Vercel (Linux)
except ImportError:
    from tensorflow.lite import Interpreter  # used on your Windows laptop

HERE = Path(__file__).parent
interpreter = Interpreter(model_path=str(HERE / "model.tflite"))
interpreter.allocate_tensors()
input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]
lock = threading.Lock()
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
    x = np.asarray(img, dtype=np.float32)[None]
    with lock:
        interpreter.set_tensor(input_index, x)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_index)[0]
    top = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:3]
    return {"sure": bool(probs[top[0]] >= 0.7),
            "results": [{"label": labels[i], "confidence": float(probs[i])} for i in top]}