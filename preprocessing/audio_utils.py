import librosa
import numpy as np

import os
import subprocess
import tempfile
import imageio_ffmpeg

def load_audio(file_path, sr=22050, duration=3):
    """
    Load audio file, resample, and pad/truncate to fixed duration.
    Automatically converts unsupported browser formats like WebM to WAV.
    """
    try:
        y, sr_out = librosa.load(file_path, sr=sr, duration=duration)
    except Exception as e:
        # If loading fails (e.g. WebM/OGG without system ffmpeg), use imageio_ffmpeg to convert
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        
        # Create a temporary WAV file
        temp_dir = tempfile.gettempdir()
        temp_wav = os.path.join(temp_dir, "temp_converted_audio.wav")
        
        # Convert to PCM WAV
        cmd = [
            ffmpeg_exe,
            '-y',             # Overwrite
            '-i', file_path,  # Input file
            '-ac', '1',       # Mono
            '-ar', str(sr),   # Sample rate
            temp_wav          # Output file
        ]
        
        # Run conversion silently
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Load the converted WAV file
        y, sr_out = librosa.load(temp_wav, sr=sr, duration=duration)
        
        # Clean up
        if os.path.exists(temp_wav):
            os.remove(temp_wav)

    # Pad or truncate to ensure fixed length
    max_length = sr * duration
    if len(y) > max_length:
        y = y[:max_length]
    else:
        y = np.pad(y, (0, max_length - len(y)), mode='constant')
        
    return y, sr

def remove_noise(y):
    """
    Simple noise removal by thresholding. 
    (In a real scenario, use more advanced techniques like spectral gating).
    """
    threshold = np.mean(np.abs(y)) * 0.1
    y_clean = np.where(np.abs(y) > threshold, y, 0)
    return y_clean

def normalize_audio(y):
    """
    Normalize audio array to be between -1 and 1.
    """
    max_val = np.max(np.abs(y))
    if max_val > 0:
        return y / max_val
    return y

def add_background_noise(y, noise_factor=0.005):
    """Data augmentation: add white noise."""
    noise = np.random.randn(len(y))
    augmented_data = y + noise_factor * noise
    return augmented_data

def pitch_shift(y, sr, n_steps=2):
    """Data augmentation: change pitch."""
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)

def time_stretch(y, rate=0.8):
    """Data augmentation: stretch time."""
    return librosa.effects.time_stretch(y, rate=rate)
