# 🎙️ Emotion Recognition from Speech

> An end-to-end deep learning system that detects human emotions from audio recordings using a hybrid **CNN + BiLSTM + Attention** architecture, served via a **FastAPI** backend and visualized through a **React + TypeScript** dashboard.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
  - [Docker Setup](#-docker-setup)
- [API Reference](#-api-reference)
- [Model Details](#-model-details)
- [Audio Feature Engineering](#-audio-feature-engineering)
- [Training the Model](#-training-the-model)
- [Supported Emotions](#-supported-emotions)
- [Contributing](#-contributing)

---

## 🧠 Overview

This project is a full-stack **Speech Emotion Recognition (SER)** system. It takes audio files (`.wav`, `.mp3`, `.flac`) as input, extracts rich acoustic features, runs them through a trained deep learning model, and returns the detected emotion along with per-class confidence probabilities.

The system is designed with a clean separation of concerns:

| Layer | Technology | Role |
|-------|-----------|------|
| **ML Pipeline** | TensorFlow / Keras | Feature extraction, training, inference |
| **API Server** | FastAPI + SQLAlchemy | REST endpoints, history persistence |
| **Dashboard** | React + TypeScript + Vite | Visualization and audio upload UI |
| **Database** | SQLite | Prediction history storage |
| **Container** | Docker + Docker Compose | Portable deployment |

---

## ✨ Features

- 🎤 **Upload & Predict** — Upload `.wav`, `.mp3`, or `.flac` audio and receive instant emotion predictions
- 📊 **Confidence Scores** — Per-emotion probability breakdown for each prediction
- 🗃️ **Prediction History** — All predictions stored in SQLite and accessible via API
- 📈 **Dashboard Stats** — Aggregated stats including total predictions and accuracy estimates
- 🐳 **Docker Ready** — One-command deployment via Docker Compose
- 🔄 **Dummy Mode** — API runs in demo mode without a trained model for UI development
- 📡 **REST API** — Fully documented FastAPI endpoints with auto-generated Swagger UI

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────┐
│                   React Frontend                   │
│        (Vite + TypeScript + TailwindCSS)           │
└─────────────────────┬────────────────────────────┘
                      │ HTTP (Axios)
                      ▼
┌──────────────────────────────────────────────────┐
│               FastAPI Backend (Port 8000)          │
│  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │
│  │ /predict │  │ /history │  │/dashboard/stats│  │
│  └────┬─────┘  └──────────┘  └────────────────┘  │
│       │                                            │
│  ┌────▼──────────────────────────────┐             │
│  │         Inference Pipeline         │             │
│  │  1. Feature Extraction (librosa)   │             │
│  │  2. CNN + BiLSTM + Attention Model │             │
│  │  3. Return emotion + probabilities │             │
│  └───────────────────────────────────┘             │
│                                                    │
│  ┌────────────────────────────────────┐            │
│  │         SQLite Database             │            │
│  │   (PredictionHistory records)       │            │
│  └────────────────────────────────────┘            │
└──────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

### Backend
| Package | Purpose |
|---------|---------|
| `fastapi` | High-performance REST API framework |
| `uvicorn` | ASGI server |
| `tensorflow` / `keras` | Deep learning model |
| `librosa` | Audio loading & feature extraction |
| `soundfile` | Audio I/O |
| `SQLAlchemy` | ORM for SQLite persistence |
| `numpy` / `pandas` | Numerical computation |
| `scikit-learn` | Train/test splitting, utilities |
| `matplotlib` / `seaborn` | Visualization (training plots) |
| `python-multipart` | File upload handling |

### Frontend
| Package | Purpose |
|---------|---------|
| `react` + `react-dom` | UI library |
| `typescript` | Type-safe JavaScript |
| `vite` | Lightning-fast build tool |
| `tailwindcss` | Utility-first CSS framework |
| `framer-motion` | Smooth animations |
| `chart.js` + `recharts` | Data visualization |
| `axios` | HTTP client |
| `lucide-react` | Icon library |

---

## 📁 Project Structure

```
emotion-recognition/
│
├── backend/                    # FastAPI application
│   ├── main.py                 # App initialization, CORS, router setup
│   ├── routes.py               # API endpoint definitions
│   ├── models.py               # SQLAlchemy ORM models
│   ├── database.py             # DB engine & session management
│   └── config.py               # Configuration (env vars, settings)
│
├── models/                     # Deep learning model architecture
│   └── architecture.py         # Hybrid CNN + BiLSTM + Attention model
│
├── preprocessing/              # Audio processing pipeline
│   ├── audio_utils.py          # Audio loading, denoising, normalization
│   └── feature_extraction.py   # MFCC, Mel, Chroma, Contrast, Tonnetz
│
├── inference/                  # Model loading & prediction
│   └── predict.py              # predict_emotion() function
│
├── training/                   # Model training pipeline
│   └── train.py                # Train with callbacks (EarlyStopping, etc.)
│
├── frontend/                   # React TypeScript dashboard
│   ├── src/                    # Source components and pages
│   ├── index.html              # App entry point
│   ├── vite.config.ts          # Vite configuration
│   └── tailwind.config.js      # Tailwind configuration
│
├── uploads/                    # Uploaded audio files (auto-created)
├── reports/                    # Static report files (auto-created)
├── saved_models/               # Trained model weights (.h5 files)
├── emotion_recognition.db      # SQLite database
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Backend container definition
├── docker-compose.yml          # Multi-service orchestration
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- Node.js 18+ & npm
- FFmpeg (required by librosa for audio processing)
- Docker & Docker Compose *(optional)*

---

### Backend Setup

**1. Create and activate a virtual environment:**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Run the FastAPI server:**
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

**4. Access the API docs:**

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger UI.

---

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The dashboard will be available at [http://localhost:5173](http://localhost:5173).

---

### 🐳 Docker Setup

Run the entire stack with a single command:

```bash
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Backend API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |

---

## 📡 API Reference

### `POST /api/v1/predict`
Upload an audio file and receive an emotion prediction.

**Request:** `multipart/form-data`
| Field | Type | Description |
|-------|------|-------------|
| `file` | File | Audio file (`.wav`, `.mp3`, `.flac`) |

**Response:**
```json
{
  "status": "success",
  "data": {
    "emotion": "Happy",
    "confidence": 0.92,
    "probabilities": {
      "Neutral": 0.02,
      "Calm": 0.01,
      "Happy": 0.92,
      "Sad": 0.01,
      "Angry": 0.01,
      "Fear": 0.01,
      "Disgust": 0.01,
      "Surprised": 0.01
    },
    "duration": 3.0
  },
  "record_id": 42
}
```

---

### `GET /api/v1/history`
Retrieve past prediction records.

| Query Param | Default | Description |
|-------------|---------|-------------|
| `skip` | `0` | Number of records to skip (pagination) |
| `limit` | `100` | Max records to return |

---

### `GET /api/v1/dashboard/stats`
Get aggregated prediction statistics.

**Response:**
```json
{
  "status": "success",
  "data": {
    "total_predictions": 150,
    "average_confidence": 0.85,
    "accuracy_estimate": 0.92
  }
}
```

---

## 🤖 Model Details

The model uses a **Hybrid CNN + BiLSTM + Attention** architecture:

```
Input (feature vector)
        │
  ┌─────▼──────┐
  │  Conv1D    │  256 filters, kernel=5
  │  BatchNorm │
  │  ReLU      │
  │  MaxPool   │  pool_size=2
  │  Dropout   │  rate=0.3
  └─────┬──────┘
        │
  ┌─────▼──────┐
  │  Conv1D    │  128 filters, kernel=5
  │  BatchNorm │
  │  ReLU      │
  │  MaxPool   │  pool_size=2
  │  Dropout   │  rate=0.3
  └─────┬──────┘
        │
  ┌─────▼──────┐
  │  BiLSTM    │  128 units, return_sequences=True
  └─────┬──────┘
        │
  ┌─────▼──────┐
  │  Attention │  Custom attention layer
  └─────┬──────┘
        │
  ┌─────▼──────┐
  │  Dense 64  │  ReLU + Dropout(0.3)
  └─────┬──────┘
        │
  ┌─────▼──────┐
  │  Dense 8   │  Softmax output (8 emotion classes)
  └────────────┘
```

**Optimizer:** Adam (`lr=1e-3`) | **Loss:** Categorical Cross-Entropy

---

## 🎛️ Audio Feature Engineering

Each audio file is processed through a multi-feature extraction pipeline using `librosa`:

| Feature | Description | Dimensions |
|---------|-------------|------------|
| **MFCC** | Mel-Frequency Cepstral Coefficients | 40 |
| **Mel Spectrogram** | Energy distribution across mel bands | 128 |
| **Chroma STFT** | Harmonic/pitch content | 12 |
| **Spectral Contrast** | Difference between peaks and valleys | 7 |
| **Tonnetz** | Tonal centroid features | 6 |

All features are mean-pooled across time and concatenated into a single feature vector. Audio is also pre-processed with **noise removal** and **amplitude normalization** before feature extraction.

---

## 🏋️ Training the Model

1. **Prepare your dataset** (e.g., [RAVDESS](https://zenodo.org/record/1188976)):
   ```bash
   # Generate numpy arrays from your audio dataset
   # X.npy: (num_samples, num_features)
   # y.npy: (num_samples, num_classes) — one-hot encoded
   ```

2. **Run feature extraction** on your dataset to produce `X.npy` and `y.npy`.

3. **Start training:**
   ```python
   # Edit training/train.py and load your arrays:
   import numpy as np
   from training.train import train_model

   X = np.load('dataset/X.npy')
   y = np.load('dataset/y.npy')
   train_model(X, y, epochs=100, batch_size=32)
   ```

4. **Training callbacks:**
   - `EarlyStopping` — stops if `val_loss` doesn't improve for 15 epochs
   - `ModelCheckpoint` — saves best model to `saved_models/best_model.h5`
   - `ReduceLROnPlateau` — reduces learning rate by 0.2× on plateau
   - `TensorBoard` — logs stored in `logs/fit/`

5. **Monitor with TensorBoard:**
   ```bash
   tensorboard --logdir logs/fit
   ```

---

## 😊 Supported Emotions

The model is trained on the **RAVDESS** emotion label standard:

| ID | Emotion | ID | Emotion |
|----|---------|----|---------|
| 0 | 😐 Neutral | 4 | 😡 Angry |
| 1 | 😌 Calm | 5 | 😨 Fear |
| 2 | 😄 Happy | 6 | 🤢 Disgust |
| 3 | 😢 Sad | 7 | 😲 Surprised |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'Add some feature'`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">
  Built with ❤️ using FastAPI, TensorFlow, and React
</div>
