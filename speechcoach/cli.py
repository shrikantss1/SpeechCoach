from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from .chat import run_chat
from .metrics import analyze
from .prosody import analyze_prosody
from .record import record
from .report import DEFAULT_MODEL, build_prompt, generate_report
from .transcribe import speech_spans, transcribe

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    file: Optional[Path] = typer.Argument(None, exists=True, help="Audio file; omit to record."),
    model: str = typer.Option("small.en", help="Whisper model, e.g. medium.en or large-v3."),
    words: bool = typer.Option(False, "--words", help="Show word timestamps."),
    report: bool = typer.Option(
        False, "--report", help="Send the audio to Gemini for a coaching report."
    ),
    chat: bool = typer.Option(False, "--chat", help="Hold a conversation, then get a report."),
    mute: bool = typer.Option(False, help="In --chat, don't read questions aloud."),
    topic: str = typer.Option("", help="The question or topic you were answering."),
    coach_model: str = typer.Option(DEFAULT_MODEL, help="Gemini model for the report."),
):
    """Record (or load) one answer and report pace, pauses, pitch and loudness."""
    if chat:
        if file:
            raise typer.BadParameter("--chat records live and takes no audio file.")

        def analyze_answer(path: Path):
            heard = transcribe(path, model)
            measured = analyze(heard, speech_spans(path))
            measured.update(analyze_prosody(path, heard) if heard else {})
            return " ".join(w.text for w in heard), measured

        run_chat(analyze_answer, topic, coach_model, mute, console)
        return

    path = file or record()
    console.print(f"Analyzing {path} ...")
    transcript = transcribe(path, model)
    result = analyze(transcript, speech_spans(path))

    if not result["word_count"]:
        console.print("No speech detected.")
        raise typer.Exit(1)

    console.print("\n[bold]Transcript[/bold]")
    console.print(" ".join(w.text for w in transcript), markup=False)

    if words:
        table = Table("start", "end", "word")
        for w in transcript:
            table.add_row(f"{w.start:.2f}", f"{w.end:.2f}", w.text)
        console.print(table)

    summary = Table("measure", "value")
    summary.add_row("Words", str(result["word_count"]))
    summary.add_row("Duration", f"{result['duration_s']} s")
    summary.add_row("Pace (with pauses)", f"{result['words_per_minute']} wpm")
    summary.add_row("Articulation rate", f"{result['articulation_wpm']} wpm")
    summary.add_row("Pauses", str(len(result["pauses"])))
    summary.add_row("Long mid-sentence pauses", str(len(result["long_mid_sentence_pauses"])))
    summary.add_row("Fillers", str(len(result["fillers"])))
    summary.add_row("Word repetitions", str(len(result["repetitions"])))
    prosody = analyze_prosody(path, transcript)
    if prosody:
        summary.add_row("Median pitch", f"{prosody['median_pitch_hz']} Hz")
        summary.add_row(
            "Pitch range",
            f"{prosody['pitch_range_semitones']} semitones ({prosody['intonation']})",
        )
        summary.add_row("Loudness variation", f"{prosody['loudness_variation_db']} dB")
    console.print(summary)

    for p in result["long_mid_sentence_pauses"]:
        console.print(
            f"  {p['length']} s pause at {p['at']} s, before '{p['before_word']}'", markup=False
        )

    if prosody.get("sentence_endings"):
        endings = Table("sentence ends with", "pitch", "volume")
        for e in prosody["sentence_endings"]:
            last_words = " ".join(e["sentence"].split()[-4:])
            endings.add_row(
                Text(last_words), e["pitch"], "trails off" if e["trails_off"] else "held"
            )
        console.print(endings)

    if report:
        console.print()
        text = " ".join(w.text for w in transcript)
        prompt = build_prompt(text, {**result, **prosody}, topic)
        try:
            with console.status("Gemini is writing your report (Ctrl+C to cancel)..."):
                feedback, used = generate_report(path, prompt, coach_model, console.print)
        except Exception as error:  # keep the local results visible on any API failure
            console.print(f"Report failed: {error}", markup=False)
            console.print(f"Retry without re-recording: python -m speechcoach {path} --report")
            raise typer.Exit(1)
        console.print(Markdown(feedback))
        out = Path("reports") / f"{path.stem}.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(feedback)
        console.print(f"\nWritten by {used}. Saved to {out}")
