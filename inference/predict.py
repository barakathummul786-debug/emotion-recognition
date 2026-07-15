import os
import numpy as np
import tensorflow as tf
from preprocessing.feature_extraction import extract_features
from models.architecture import AttentionLayer

# Define the emotions based on RAVDESS standard mapping
EMOTION_MAP = {
    0: "Neutral",
    1: "Calm",
    2: "Happy",
    3: "Sad",
    4: "Angry",
    5: "Fear",
    6: "Disgust",
    7: "Surprised"
}

_model = None

def load_trained_model():
    global _model
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models", "best_model.h5")
    if os.path.exists(model_path):
        _model = tf.keras.models.load_model(model_path, custom_objects={'AttentionLayer': AttentionLayer})
    else:
        print("Warning: Model not found at", model_path)
        # Dummy initialization for testing API without real model
        _model = "DUMMY"

def predict_emotion(audio_file_path):
    """
    Predict emotion from a single audio file.
    Returns a dictionary with prediction details.
    """
    if _model is None:
        load_trained_model()
        
    try:
        # 1. Extract features
        features = extract_features(audio_file_path)
        
        # 2. Reshape for model (1, num_features, 1)
        features = np.expand_dims(features, axis=0)
        features = np.expand_dims(features, axis=-1)
        
        if _model == "DUMMY":
            # For UI testing before training is complete
            import random
            pred_idx = random.randint(0, 7)
            confidence = round(random.uniform(0.7, 0.99), 2)
            probabilities = {EMOTION_MAP[i]: round(random.uniform(0.01, 0.1), 2) for i in range(8)}
            probabilities[EMOTION_MAP[pred_idx]] = confidence
        else:
            # 3. Predict
            predictions = _model.predict(features)[0]
            pred_idx = np.argmax(predictions)
            confidence = float(predictions[pred_idx])
            
            probabilities = {EMOTION_MAP[i]: float(predictions[i]) for i in range(len(EMOTION_MAP))}
            
        emotion = EMOTION_MAP[pred_idx]
        
        return {
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": probabilities,
            "duration": 3.0 # Can be extracted properly in feature_extraction
        }
    except Exception as e:
        print(f"Error in prediction: {e}")
        return {
            "emotion": "Error",
            "confidence": 0.0,
            "probabilities": {}
        }
