# Image Classifier
Next.js + React + Tailwind front end, FastAPI + TensorFlow (MobileNetV2) back end.

Needs: Python 3.11 (not 3.14) and Node.js 18.17 or newer.

## 1. Train and start the back end (PowerShell)
    cd backend
    py -3.11 -m venv venv
    .\venv\Scripts\python -m pip install -r requirements.txt
    .\venv\Scripts\python train.py "C:\Users\Guganashri Nishwin\Downloads\archive (3)"
    .\venv\Scripts\python -m uvicorn main:app --port 8000

The first training run needs internet to download the MobileNetV2 weights.

## 2. Start the front end (second PowerShell window)
    cd frontend
    npm install
    npm run dev

Open http://localhost:3000

The dataset folder must contain one sub-folder of images per class.
