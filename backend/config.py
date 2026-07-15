import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Emotion Recognition API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Database
    DATABASE_URL: str = "sqlite:///./emotion_recognition.db"
    
    # Model
    MODEL_PATH: str = os.path.join("saved_models", "best_model.h5")
    
    # Audio Settings
    SAMPLE_RATE: int = 22050
    DURATION: int = 3
    
    class Config:
        case_sensitive = True

settings = Settings()
