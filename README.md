# VoiceAgent: speech coach (CLI)

Record an answer and get its transcript, pace, pauses, fillers, repetitions, pitch and loudness. Measurements run locally.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m speechcoach                 # record from the microphone
.venv/bin/python -m speechcoach answer.wav      # analyze an existing file
.venv/bin/python -m speechcoach --words --model medium.en
.venv/bin/python -m speechcoach --report --topic "Explain DNS"   # coaching report
.venv/bin/python -m speechcoach --chat --topic "DNS"           # conversation, then one report
.venv/bin/python -m unittest discover -s tests -t .
```

The first run downloads the Whisper model. Recordings are saved in `recordings/` (git-ignored).
`--report` needs `GEMINI_API_KEY` in `.env`. It sends the audio and measurements to Google,
and saves the report in `reports/` (git-ignored). On Gemini's free tier, Google may use what you
send to improve its products. For a stronger model, when it isn't busy:
`--coach-model gemini-3.8-flash`.

Pause and repetition detection is a practice aid, not a clinical assessment.
