from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

app = FastAPI(
    title="Emotion Recognition API",
    description="Enterprise API for predicting human emotions from speech audio using Deep Learning.",
    version="1.0.0",
)

# CORS Middleware to allow requests from the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the actual frontend domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure upload directories exist
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Mount static files for reports if needed
app.mount("/reports", StaticFiles(directory=REPORTS_DIR), name="reports")

from backend.database import engine, Base
from backend.routes import router as api_router

Base.metadata.create_all(bind=engine)

@app.get("/")
async def root():
    return {
        "status": "success",
        "message": "Emotion Recognition API is running.",
        "version": "1.0.0"
    }

app.include_router(api_router, prefix="/api/v1")
