"""Pitch and loudness measurements. Thresholds are starting points to tune on real recordings."""
from pathlib import Path

import numpy as np
import parselmouth

STEP = 0.01  # seconds between pitch/loudness frames
MONOTONE_RANGE_ST = 4.0  # pitch range below this sounds flat
LIVELY_RANGE_ST = 9.0
ENDING_WINDOW = 0.5  # seconds at the end of a sentence
PITCH_MOVE_ST = 1.5
TRAIL_OFF_DB = -6.0


def _semitones(hz, reference):
    return 12 * np.log2(hz / reference)


def _sentences(words):
    """(start, end, text) for each run of words ending in . ? or !"""
    current = []
    for w in words:
        current.append(w)
        if w.text.endswith((".", "?", "!")) or w is words[-1]:
            yield current[0].start, current[-1].end, " ".join(x.text for x in current)
            current = []


def analyze_prosody(path: Path, words) -> dict:
    sound = parselmouth.Sound(str(path))
    pitch = sound.to_pitch(time_step=STEP, pitch_floor=75, pitch_ceiling=500)
    intensity = sound.to_intensity(minimum_pitch=75, time_step=STEP)

    times = pitch.xs()
    hz = pitch.selected_array["frequency"]  # 0 where unvoiced
    voiced = hz > 0
    if voiced.sum() < 20:  # under 0.2 s of voiced sound
        return {}

    db = np.interp(times, intensity.xs(), intensity.values[0])
    median_hz = float(np.median(hz[voiced]))
    # Percentiles ignore the occasional octave error from the pitch tracker.
    low, high = np.percentile(_semitones(hz[voiced], median_hz), [5, 95])
    pitch_range = float(high - low)
    speech_db = float(np.median(db[voiced]))
    quiet, loud = np.percentile(db[voiced], [10, 90])

    endings = []
    for start, end, text in _sentences(words):
        sentence = voiced & (times >= start) & (times <= end)
        tail = np.flatnonzero(sentence)[-int(ENDING_WINDOW / STEP):]
        if len(tail) < 10:
            continue
        third = len(tail) // 3
        move = float(
            _semitones(np.median(hz[tail[-third:]]), np.median(hz[tail[:third]]))
        )
        endings.append(
            {
                "sentence": text,
                "at": round(float(end), 2),
                "pitch": "rising" if move >= PITCH_MOVE_ST
                else "falling" if move <= -PITCH_MOVE_ST else "level",
                "trails_off": bool(
                    np.median(db[tail]) - np.median(db[sentence]) <= TRAIL_OFF_DB
                ),
            }
        )

    return {
        "median_pitch_hz": round(median_hz),
        "pitch_range_semitones": round(pitch_range, 1),
        "intonation": "flat" if pitch_range < MONOTONE_RANGE_ST
        else "lively" if pitch_range >= LIVELY_RANGE_ST else "moderate",
        # Relative only: absolute level depends on the microphone and its distance.
        "loudness_variation_db": round(float(loud - quiet), 1),
        "speech_level_db": round(speech_db, 1),
        "sentence_endings": endings,
    }
