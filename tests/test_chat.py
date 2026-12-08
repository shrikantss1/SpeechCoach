import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from rich.console import Console

from speechcoach.chat import run_chat


class ChatTest(unittest.TestCase):
    def test_two_turns_then_one_report(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "a.wav"
            audio.write_bytes(b"fake")
            answers = iter([audio, audio, None])
            client = MagicMock()
            client.models.generate_content.side_effect = [
                MagicMock(text="Why?"), MagicMock(text="How?"), MagicMock(text="REPORT")
            ]
            run_chat(
                lambda path: ("my answer", {"words_per_minute": 120}),
                mute=True, model="m", console=Console(quiet=True), client=client,
                record_answer=lambda allow_quit: next(answers), out_dir=Path(folder),
            )
            saved = next(Path(folder).glob("session-*.md")).read_text()
            self.assertIn("REPORT", saved)
            self.assertIn("Coach: Why?", saved)
            self.assertEqual(client.files.upload.call_count, 2)
            self.assertEqual(client.files.delete.call_count, 2)


if __name__ == "__main__":
    unittest.main()
