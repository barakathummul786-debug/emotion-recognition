import librosa
import numpy as np
from preprocessing.audio_utils import load_audio, remove_noise, normalize_audio

def extract_features(file_path):
    """
    Extract MFCC, Mel Spectrogram, Chroma, Spectral Contrast, Tonnetz.
    """
    y, sr = load_audio(file_path)
    y = remove_noise(y)
    y = normalize_audio(y)
    
    # MFCC
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfccs_mean = np.mean(mfccs.T, axis=0)
    
    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_mean = np.mean(mel.T, axis=0)
    
    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma.T, axis=0)
    
    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean = np.mean(contrast.T, axis=0)
    
    # Tonnetz
    # Note: Tonnetz requires harmonic component of the audio
    y_harmonic, _ = librosa.effects.hpss(y)
    tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
    tonnetz_mean = np.mean(tonnetz.T, axis=0)
    
    # Concatenate all features
    features = np.hstack([
        mfccs_mean,
        mel_mean,
        chroma_mean,
        contrast_mean,
        tonnetz_mean
    ])
    
    return features
