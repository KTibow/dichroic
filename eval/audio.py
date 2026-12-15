"""Audio I/O for the eval sets: float32 [2, samples] at 44.1 kHz."""
import subprocess

import numpy as np
import soundfile as sf

SR = 44100


def load(path, sr=SR):
    """-> float32 [channels=2, samples] at sr. Anything ffmpeg reads; wav/flac at sr are read directly."""
    try:
        x, fsr = sf.read(path, dtype="float32", always_2d=True)
        if fsr == sr:
            x = x.T
            return np.ascontiguousarray(np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2])
    except sf.LibsndfileError:
        pass
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.ascontiguousarray(np.frombuffer(raw, np.float32).reshape(-1, 2).T)


def save(path, x, sr=SR):
    sf.write(path, np.asarray(x).T, sr, subtype="PCM_16" if path.endswith(".flac") else "FLOAT")

