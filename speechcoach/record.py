"""Microphone capture: 16 kHz mono, started and stopped with Enter."""
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16_000


def record(out_dir: Path = Path("recordings"), allow_quit: bool = False) -> Path | None:
    """Return the saved WAV, or None if the user typed q (only with allow_quit)."""
    chunks: list[np.ndarray] = []

    def callback(indata, frames, time, status):
        chunks.append(indata.copy())

    hint = " (q to finish)" if allow_quit else ""
    reply = input(f"Press Enter to start recording{hint}...")
    if allow_quit and reply.strip().lower() == "q":
        return None
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input("Recording. Press Enter to stop.")

    if not chunks:
        raise RuntimeError("No audio captured. Check microphone permission for your terminal.")
    audio = np.concatenate(chunks)
    if not np.any(audio):
        raise RuntimeError("Recording is silent. Check microphone permission for your terminal.")

    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.wav"
    sf.write(path, audio, SAMPLE_RATE)
    return path
