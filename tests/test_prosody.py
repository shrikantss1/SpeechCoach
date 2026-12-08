import tempfile
import unittest
from collections import namedtuple
from pathlib import Path

import numpy as np
import soundfile as sf

from speechcoach.prosody import analyze_prosody

W = namedtuple("W", "text start end")
RATE = 16_000


def tone(hz, amplitude):
    """A tone following per-sample frequency and amplitude arrays."""
    return amplitude * np.sin(2 * np.pi * np.cumsum(hz) / RATE)


def run(audio):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.wav"
        sf.write(path, audio, RATE)
        return analyze_prosody(path, [W("test.", 0, len(audio) / RATE)])


class ProsodyTest(unittest.TestCase):
    def test_steady_tone_is_flat_and_held(self):
        r = run(tone(np.full(2 * RATE, 150.0), np.full(2 * RATE, 0.5)))
        self.assertEqual(r["median_pitch_hz"], 150)
        self.assertEqual(r["intonation"], "flat")
        self.assertEqual(r["sentence_endings"][0]["pitch"], "level")
        self.assertFalse(r["sentence_endings"][0]["trails_off"])

    def test_rising_ending_that_trails_off(self):
        hz = np.concatenate([np.full(3 * RATE // 2, 120.0), np.linspace(120, 220, RATE // 2)])
        amplitude = np.concatenate([np.full(3 * RATE // 2, 0.5), np.full(RATE // 2, 0.1)])
        ending = run(tone(hz, amplitude))["sentence_endings"][0]
        self.assertEqual(ending["pitch"], "rising")
        self.assertTrue(ending["trails_off"])

    def test_silence(self):
        self.assertEqual(run(np.zeros(RATE)), {})


if __name__ == "__main__":
    unittest.main()
