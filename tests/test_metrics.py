import unittest
from collections import namedtuple

from speechcoach.metrics import analyze

W = namedtuple("W", "text start end")


class AnalyzeTest(unittest.TestCase):
    def test_pace_pause_filler_repeat(self):
        words = [W("I", 0, 0.2), W("I", 0.3, 0.5), W("um,", 0.6, 1.0), W("agree.", 2.5, 3.0)]
        r = analyze(words, [(0, 1.0), (2.5, 3.0)])
        self.assertEqual(r["words_per_minute"], 80)
        self.assertEqual(r["articulation_wpm"], 160)
        self.assertEqual(r["long_mid_sentence_pauses"][0]["before_word"], "agree.")
        self.assertEqual([f["word"] for f in r["fillers"]], ["um"])
        self.assertEqual([x["word"] for x in r["repetitions"]], ["i"])

    def test_dash_between_repeats(self):
        words = [W("they", 0, 0.2), W("-", 0.2, 0.3), W("they", 0.3, 0.5)]
        r = analyze(words, [(0, 0.5)])
        self.assertEqual(r["word_count"], 2)
        self.assertEqual(len(r["repetitions"]), 1)

    def test_no_speech(self):
        self.assertEqual(analyze([], [])["word_count"], 0)


if __name__ == "__main__":
    unittest.main()
