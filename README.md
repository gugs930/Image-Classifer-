
# Image Classifier

A web app that classifies scanned or uploaded images using transfer learning with MobileNetV2.

**Live demo:** https://image-classifer-a2nj.vercel.app

## Tech stack

- **Front end:** Next.js, React, Tailwind CSS
- **Back end:** FastAPI (Python)
- **Model:** TensorFlow, MobileNetV2

## Prerequisites

- Python 3.11 (not 3.14)
- Node.js 18.17 or newer
- An image dataset (from Kaggle)

## Dataset format

The dataset folder must contain one sub-folder per class, each holding that class's images:

```
dataset/
  class_a/
    image1.jpg
  class_b/
    image2.jpg
```

## Getting started

Clone the repository:

```powershell
git clone https://github.com/gugs930/Image-Classifer-
cd Image-Classifer-
```

### 1. Train the model and start the back end

```powershell
cd backend
py -3.11 -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python train.py "C:\path\to\dataset"
.\venv\Scripts\python -m uvicorn main:app --port 8000
```

The first training run needs internet access to download the MobileNetV2 weights.

### 2. Start the front end

Open a second PowerShell window in the project folder:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:3000
