"""Local transcription with word timestamps, plus speech/silence detection."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLE_RATE = 16_000
# Nudges Whisper to keep fillers and repeats instead of tidying them away.
VERBATIM_PROMPT = "Umm, so, uh, I- I mean, it's, like, you know, th- the thing is..."


@dataclass
class Word:
    text: str
    start: float
    end: float


@lru_cache(maxsize=1)  # load once per run, not once per answer
def _load(model_name: str) -> WhisperModel:
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe(path: Path, model_name: str) -> list[Word]:
    model = _load(model_name)
    segments, _ = model.transcribe(
        str(path),
        language="en",
        word_timestamps=True,
        initial_prompt=VERBATIM_PROMPT,
        condition_on_previous_text=False,
    )
    return [Word(w.word.strip(), w.start, w.end) for s in segments for w in s.words]


def speech_spans(path: Path) -> list[tuple[float, float]]:
    """(start, end) seconds of detected speech. More reliable for pauses than word times."""
    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    options = VadOptions(min_silence_duration_ms=250, speech_pad_ms=30)
    return [
        (t["start"] / SAMPLE_RATE, t["end"] / SAMPLE_RATE)
        for t in get_speech_timestamps(audio, options)
    ]
