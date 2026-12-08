import unittest
from unittest.mock import MagicMock

from google.genai import errors

from speechcoach.report import FALLBACK_MODEL, build_prompt, write_report


class PromptTest(unittest.TestCase):
    def test_includes_topic_transcript_and_measurements(self):
        prompt = build_prompt("hello there", {"words_per_minute": 134}, "Explain DNS")
        for expected in ("Explain DNS", "hello there", '"words_per_minute": 134'):
            self.assertIn(expected, prompt)

    def test_topic_is_optional(self):
        self.assertNotIn("topic", build_prompt("hi", {}))


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "x"}})


class FallbackTest(unittest.TestCase):
    def test_busy_model_falls_back(self):
        client = MagicMock()
        client.models.generate_content.side_effect = [api_error(503), MagicMock(text="ok")]
        result = write_report(client, "main", [], notify=lambda _: None)
        self.assertEqual(result, ("ok", FALLBACK_MODEL))

    def test_bad_key_does_not_fall_back(self):
        client = MagicMock()
        client.models.generate_content.side_effect = api_error(401)
        with self.assertRaises(errors.APIError):
            write_report(client, "main", [])
        self.assertEqual(client.models.generate_content.call_count, 1)


if __name__ == "__main__":
    unittest.main()
