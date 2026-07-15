from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from sqlalchemy.orm import Session
from backend.database import get_db
from backend.models import PredictionHistory
from inference.predict import predict_emotion
import os
import shutil
from datetime import datetime

router = APIRouter()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/predict")
async def predict_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.endswith(('.wav', '.mp3', '.flac')):
        raise HTTPException(status_code=400, detail="Invalid file type. Only .wav, .mp3, .flac allowed.")
    
    file_path = os.path.join(UPLOAD_DIR, f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # Dummy call to inference (to be implemented in ML part)
        result = predict_emotion(file_path)
        
        # Save to DB
        db_record = PredictionHistory(
            filename=file.filename,
            emotion=result["emotion"],
            confidence=result["confidence"],
            duration=result.get("duration", 0.0)
        )
        db.add(db_record)
        db.commit()
        db.refresh(db_record)
        
        return {
            "status": "success",
            "data": result,
            "record_id": db_record.id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/history")
def get_history(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    records = db.query(PredictionHistory).order_by(PredictionHistory.timestamp.desc()).offset(skip).limit(limit).all()
    return {"status": "success", "data": records}

@router.get("/dashboard/stats")
def get_dashboard_stats(db: Session = Depends(get_db)):
    total = db.query(PredictionHistory).count()
    # In a real scenario, we'd aggregate. Here's a placeholder.
    return {
        "status": "success",
        "data": {
            "total_predictions": total,
            "average_confidence": 0.85, # placeholder
            "accuracy_estimate": 0.92   # placeholder
        }
    }
